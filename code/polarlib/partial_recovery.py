"""Checkpointed partial recovery cho các lần thử SC-Flip đơn.

Mục tiêu của module này là một *reference implementation* kiểm chứng được:
một retry bắt buộc lật bit ``i`` phải cho đúng cùng quỹ đạo với việc gọi lại
toàn bộ :class:`SCDecoder`, nhưng các subtree nằm hoàn toàn trước ``i`` được
khôi phục từ trace thay vì tính lại.

Trace hiện lưu partial sum của mọi node trong các mảng ``uint8``. Số phần tử
logic là N(log2(N)+1) trên mỗi frame; riêng payload ``beta_cache`` vì thế chiếm
N(log2(N)+1) **byte/frame**, không phải bit/frame. Con số này chưa gồm
overhead của dict/NumPy hay các mảng ``llr``, ``base_u`` và ``base_dec_llr``.
Đây chưa phải kiến trúc bộ nhớ RTL tối ưu; mọi
chi phí build/cache/restore đều được trả về tường minh, không được gọi là số
chu kỳ hay chi phí phần cứng.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from .sc import SCDecoder, f_exact, f_minsum, g_func


def _readonly_copy(a: np.ndarray) -> np.ndarray:
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class SCTrace:
    """Trạng thái bất biến của lần giải SC gốc."""

    N: int
    mode: str
    frozen_hash: str
    llr: np.ndarray
    base_u: np.ndarray
    base_dec_llr: np.ndarray
    beta_cache: dict[tuple[int, int], np.ndarray]
    base_f_ops: int
    base_g_ops: int
    cache_xor_ops: int
    cache_bytes: int


@dataclass(frozen=True)
class RecoveryStats:
    """Kế toán phần mềm của một lời gọi ``recover``."""

    frames: int
    retried_frames: int
    f_ops: int
    g_ops: int
    xor_ops: int
    restored_bytes: int
    restored_subtrees: int
    f_calls: int
    g_calls: int
    full_retry_node_ops: int

    @property
    def node_ops(self) -> int:
        return self.f_ops + self.g_ops

    @property
    def saved_node_ops(self) -> int:
        return self.full_retry_node_ops - self.node_ops


class CheckpointedSCDecoder:
    """SC decoder có trace và retry khôi phục một phần.

    ``decode_with_trace`` chạy baseline SC không flip. ``recover`` nhận một
    ``flip_pos`` cho từng frame; ``-1`` giữ nguyên baseline. Các vị trí flip
    khác ``-1`` phải là information bit.
    """

    def __init__(self, N: int, frozen_mask: np.ndarray, mode: str = "exact"):
        self.N = int(N)
        self.n = int(np.log2(N))
        if 2 ** self.n != self.N:
            raise ValueError("N phải là lũy thừa của 2")
        self.frozen = np.asarray(frozen_mask, dtype=bool)
        if self.frozen.shape != (self.N,):
            raise ValueError("frozen_mask phải có shape (N,)")
        if mode not in {"exact", "minsum"}:
            raise ValueError(f"mode phải là 'exact' hoặc 'minsum', nhận {mode!r}")
        self.mode = mode
        self.f = f_exact if mode == "exact" else f_minsum
        self._frozen_hash = hashlib.sha256(self.frozen.tobytes()).hexdigest()

    def decode_with_trace(self, llr: np.ndarray) -> SCTrace:
        """Giải SC gốc và dựng cache partial-sum cho partial recovery."""
        llr = np.asarray(llr)
        if llr.ndim != 2 or llr.shape[1] != self.N:
            raise ValueError("llr phải có shape (B, N)")
        core = SCDecoder(self.N, self.frozen, mode=self.mode)
        u_hat, dec_llr = core.decode(llr)
        cache: dict[tuple[int, int], np.ndarray] = {}
        xor_ops = 0

        def build(start: int, length: int) -> np.ndarray:
            nonlocal xor_ops
            if length == 1:
                beta = u_hat[:, start:start + 1]
            else:
                half = length // 2
                left = build(start, half)
                right = build(start + half, half)
                beta = np.concatenate([left ^ right, right], axis=1)
                xor_ops += left.size
            cache[(start, length)] = _readonly_copy(beta)
            return beta

        build(0, self.N)
        cache_bytes = int(sum(v.nbytes for v in cache.values()))
        return SCTrace(
            N=self.N,
            mode=self.mode,
            frozen_hash=self._frozen_hash,
            llr=_readonly_copy(llr),
            base_u=_readonly_copy(u_hat),
            base_dec_llr=_readonly_copy(dec_llr),
            beta_cache=cache,
            base_f_ops=int(core.ops["f"]),
            base_g_ops=int(core.ops["g"]),
            cache_xor_ops=int(xor_ops),
            cache_bytes=cache_bytes,
        )

    def _validate_trace(self, trace: SCTrace) -> None:
        if (trace.N != self.N or trace.mode != self.mode or
                trace.frozen_hash != self._frozen_hash):
            raise ValueError("trace không khớp N/mode/frozen_mask của decoder")

    def recover(self, trace: SCTrace, flip_pos: np.ndarray):
        """Khôi phục các retry và trả ``(u_hat, dec_llr, RecoveryStats)``."""
        self._validate_trace(trace)
        flip_pos = np.asarray(flip_pos, dtype=np.int64)
        B = trace.llr.shape[0]
        if flip_pos.shape != (B,):
            raise ValueError("flip_pos phải có shape (B,)")
        bad_range = (flip_pos < -1) | (flip_pos >= self.N)
        if np.any(bad_range):
            raise ValueError("flip_pos phải là -1 hoặc nằm trong [0, N)")
        active = flip_pos >= 0
        if np.any(self.frozen[flip_pos[active]]):
            raise ValueError("không được flip frozen bit")

        u_out = np.array(trace.base_u, copy=True)
        d_out = np.array(trace.base_dec_llr, copy=True)
        counters = dict(f=0, g=0, xor=0, restored_bytes=0,
                        restored_subtrees=0, f_calls=0, g_calls=0)

        for pos in np.unique(flip_pos[active]):
            rows = np.flatnonzero(flip_pos == pos)
            llr_g = trace.llr[rows]
            u_g = np.array(trace.base_u[rows], copy=True)
            d_g = np.array(trace.base_dec_llr[rows], copy=True)

            def recurse(lam: np.ndarray, start: int) -> np.ndarray:
                length = lam.shape[1]
                end = start + length
                if end <= pos:
                    beta = trace.beta_cache[(start, length)][rows]
                    counters["restored_bytes"] += int(beta.nbytes)
                    counters["restored_subtrees"] += 1
                    return beta
                if length == 1:
                    leaf_llr = lam[:, 0]
                    d_g[:, start] = leaf_llr
                    if self.frozen[start]:
                        bit = np.zeros(rows.size, dtype=np.uint8)
                    elif start == pos:
                        bit = trace.base_u[rows, start] ^ np.uint8(1)
                    else:
                        bit = (leaf_llr < 0).astype(np.uint8)
                    u_g[:, start] = bit
                    return bit[:, None]

                half = length // 2
                mid = start + half
                a, b = lam[:, :half], lam[:, half:]
                if pos < mid:
                    left = recurse(self.f(a, b), start)
                    counters["f"] += int(a.size)
                    counters["f_calls"] += 1
                else:
                    left = trace.beta_cache[(start, half)][rows]
                    counters["restored_bytes"] += int(left.nbytes)
                    counters["restored_subtrees"] += 1
                right = recurse(g_func(a, b, left), mid)
                counters["g"] += int(a.size)
                counters["g_calls"] += 1
                counters["xor"] += int(left.size)
                return np.concatenate([left ^ right, right], axis=1)

            recurse(llr_g, 0)
            u_out[rows] = u_g
            d_out[rows] = d_g

        retried = int(active.sum())
        full = retried * self.N * self.n
        stats = RecoveryStats(
            frames=B,
            retried_frames=retried,
            f_ops=int(counters["f"]),
            g_ops=int(counters["g"]),
            xor_ops=int(counters["xor"]),
            restored_bytes=int(counters["restored_bytes"]),
            restored_subtrees=int(counters["restored_subtrees"]),
            f_calls=int(counters["f_calls"]),
            g_calls=int(counters["g_calls"]),
            full_retry_node_ops=int(full),
        )
        return u_out, d_out, stats

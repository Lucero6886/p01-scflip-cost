"""Bit-true integer min-sum SC reference (MVP của fixed-point datapath).

Phạm vi cố ý hẹp: channel/tree LLR và quyết định SC. Module này chưa lượng tử
feature, detector/ranker, DSCF hay path metric, vì vậy không được dùng để gọi
toàn bộ selective decoder là integer-only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FixedFormat:
    """Signed two's-complement Q format với saturation."""

    width: int = 8
    frac: int = 3

    def __post_init__(self):
        if not (2 <= self.width <= 31):
            raise ValueError("width phải nằm trong [2, 31]")
        if not (0 <= self.frac < self.width):
            raise ValueError("frac phải nằm trong [0, width)")

    @property
    def scale(self) -> int:
        return 1 << self.frac

    @property
    def min_code(self) -> int:
        return -(1 << (self.width - 1))

    @property
    def max_code(self) -> int:
        return (1 << (self.width - 1)) - 1

    def saturate(self, x: np.ndarray):
        wide = np.asarray(x, dtype=np.int64)
        clipped = np.clip(wide, self.min_code, self.max_code)
        n_sat = int(np.count_nonzero(clipped != wide))
        return clipped.astype(np.int32), n_sat

    def quantize(self, x: np.ndarray):
        """Float -> code bằng round-to-nearest, ties-to-even, rồi saturation."""
        scaled = np.rint(np.asarray(x, dtype=np.float64) * self.scale)
        return self.saturate(scaled)

    def dequantize(self, code: np.ndarray) -> np.ndarray:
        return np.asarray(code, dtype=np.float64) / self.scale


def f_minsum_int(a: np.ndarray, b: np.ndarray, fmt: FixedFormat):
    """Bit-true min-sum f; zero có dấu dương như float baseline."""
    aw = np.asarray(a, dtype=np.int64)
    bw = np.asarray(b, dtype=np.int64)
    neg = (aw < 0) ^ (bw < 0)
    mag = np.minimum(np.abs(aw), np.abs(bw))
    raw = np.where(neg, -mag, mag)
    return fmt.saturate(raw)


def g_int(a: np.ndarray, b: np.ndarray, c: np.ndarray, fmt: FixedFormat):
    """Bit-true g = b + (1-2c)a với accumulator rộng rồi saturation."""
    aw = np.asarray(a, dtype=np.int64)
    bw = np.asarray(b, dtype=np.int64)
    cw = np.asarray(c, dtype=np.int64)
    raw = bw + (1 - 2 * cw) * aw
    return fmt.saturate(raw)


class FixedSCDecoder:
    """SC min-sum dùng integer code tại mọi node và saturation sau mỗi f/g."""

    def __init__(self, N: int, frozen_mask: np.ndarray,
                 fmt: FixedFormat | None = None):
        self.N = int(N)
        self.n = int(np.log2(N))
        if 2 ** self.n != self.N:
            raise ValueError("N phải là lũy thừa của 2")
        self.frozen = np.asarray(frozen_mask, dtype=bool)
        if self.frozen.shape != (self.N,):
            raise ValueError("frozen_mask phải có shape (N,)")
        self.fmt = fmt or FixedFormat()
        self.reset_ops()

    def reset_ops(self):
        self.ops = {"f": 0, "g": 0, "sat_input": 0,
                    "sat_f": 0, "sat_g": 0, "frames": 0}

    def quantize_channel(self, llr: np.ndarray) -> np.ndarray:
        q, n_sat = self.fmt.quantize(llr)
        self.ops["sat_input"] += n_sat
        return q

    def decode(self, llr: np.ndarray, flip_pos: np.ndarray | None = None):
        """Quantize float LLR rồi gọi :meth:`decode_codes`."""
        return self.decode_codes(self.quantize_channel(llr), flip_pos=flip_pos)

    def decode_codes(self, llr_code: np.ndarray,
                     flip_pos: np.ndarray | None = None):
        """Giải SC từ integer codes; trả ``(u_hat, decision_llr_codes)``."""
        raw = np.asarray(llr_code)
        if raw.ndim != 2 or raw.shape[1] != self.N:
            raise ValueError("llr_code phải có shape (B, N)")
        llr, n_sat = self.fmt.saturate(raw)
        self.ops["sat_input"] += n_sat
        B = llr.shape[0]
        if flip_pos is None:
            flip_pos = np.full(B, -1, dtype=np.int64)
        else:
            flip_pos = np.asarray(flip_pos, dtype=np.int64)
            if flip_pos.shape != (B,):
                raise ValueError("flip_pos phải có shape (B,)")
        u_hat = np.zeros((B, self.N), dtype=np.uint8)
        dec_llr = np.zeros((B, self.N), dtype=np.int32)
        state = {"idx": 0}

        def recurse(lam: np.ndarray) -> np.ndarray:
            length = lam.shape[1]
            if length == 1:
                i = state["idx"]
                leaf = lam[:, 0]
                dec_llr[:, i] = leaf
                if self.frozen[i]:
                    bit = np.zeros(B, dtype=np.uint8)
                else:
                    bit = (leaf < 0).astype(np.uint8)
                    bit ^= (flip_pos == i).astype(np.uint8)
                u_hat[:, i] = bit
                state["idx"] = i + 1
                return bit[:, None]
            half = length // 2
            a, b = lam[:, :half], lam[:, half:]
            left_llr, sat_f = f_minsum_int(a, b, self.fmt)
            left = recurse(left_llr)
            self.ops["f"] += int(a.size)
            self.ops["sat_f"] += sat_f
            right_llr, sat_g = g_int(a, b, left, self.fmt)
            right = recurse(right_llr)
            self.ops["g"] += int(a.size)
            self.ops["sat_g"] += sat_g
            return np.concatenate([left ^ right, right], axis=1)

        recurse(llr)
        self.ops["frames"] += B
        return u_hat, dec_llr

    @staticmethod
    def analytic_ops(N: int) -> dict[str, int]:
        n = int(np.log2(N))
        return {"f_per_frame": N * n // 2,
                "g_per_frame": N * n // 2,
                "total_node_ops": N * n}

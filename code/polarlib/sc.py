"""SC decoder vector hóa theo batch, đệ quy theo cây.

- mode='exact': boxplus chính xác (ổn định số); mode='minsum': xấp xỉ min-sum
  (phục vụ đánh giá deployment-aware về sau).
- Ghi lại decision LLR tại từng bit (phục vụ phân tích độ tin cậy).
- Hỗ trợ flip: flip_pos (B,) — đảo quyết định tại đúng chỉ số bit u đó rồi
  decode tiếp bình thường (phục vụ oracle SC-Flip).
- Đếm ops: số phép f, g (theo phần tử) — phục vụ complexity accounting.
"""
from __future__ import annotations

import numpy as np


def f_exact(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    sa = np.where(a >= 0, 1.0, -1.0).astype(a.dtype)
    sb = np.where(b >= 0, 1.0, -1.0).astype(b.dtype)
    m = np.minimum(np.abs(a), np.abs(b))
    corr = np.log1p(np.exp(-np.abs(a + b))) - np.log1p(np.exp(-np.abs(a - b)))
    return sa * sb * m + corr


def f_minsum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    sa = np.where(a >= 0, 1.0, -1.0).astype(a.dtype)
    sb = np.where(b >= 0, 1.0, -1.0).astype(b.dtype)
    return sa * sb * np.minimum(np.abs(a), np.abs(b))


def g_func(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """c: partial-sum bit của codeword con trái."""
    return b + (1.0 - 2.0 * c.astype(a.dtype)) * a


class SCDecoder:
    def __init__(self, N: int, frozen_mask: np.ndarray, mode: str = "exact"):
        self.N = int(N)
        self.n = int(np.log2(N))
        assert 2 ** self.n == self.N
        self.frozen = np.asarray(frozen_mask, dtype=bool)
        assert self.frozen.shape == (self.N,)
        if mode not in {"exact", "minsum"}:
            raise ValueError(f"mode phải là 'exact' hoặc 'minsum', nhận {mode!r}")
        self.f = f_exact if mode == "exact" else f_minsum
        self.mode = mode
        self.reset_ops()

    def reset_ops(self):
        self.ops = {"f": 0, "g": 0, "frames": 0}

    def decode(self, llr: np.ndarray, flip_pos: np.ndarray | None = None):
        """llr: (B, N) float32. flip_pos: (B,) int64, -1 = không flip.

        Trả về (u_hat (B,N) uint8, dec_llr (B,N) float32).
        """
        B, N = llr.shape
        assert N == self.N
        u_hat = np.zeros((B, N), dtype=np.uint8)
        dec_llr = np.zeros((B, N), dtype=np.float32)
        if flip_pos is None:
            flip_pos = np.full(B, -1, dtype=np.int64)
        state = {"idx": 0}

        def recurse(l: np.ndarray) -> np.ndarray:
            M = l.shape[1]
            if M == 1:
                i = state["idx"]
                lam = l[:, 0]
                dec_llr[:, i] = lam
                if self.frozen[i]:
                    u = np.zeros(B, dtype=np.uint8)
                else:
                    u = (lam < 0).astype(np.uint8)
                    u ^= (flip_pos == i).astype(np.uint8)
                u_hat[:, i] = u
                state["idx"] = i + 1
                return u.reshape(B, 1)
            h = M // 2
            a, b = l[:, :h], l[:, h:]
            x1 = recurse(self.f(a, b))
            self.ops["f"] += a.size  # B*h phần tử
            x2 = recurse(g_func(a, b, x1))
            self.ops["g"] += a.size
            return np.concatenate([x1 ^ x2, x2], axis=1)

        recurse(llr)
        self.ops["frames"] += B
        return u_hat, dec_llr

    @staticmethod
    def analytic_ops(N: int) -> dict:
        """Số phép f/g lý thuyết mỗi frame: mỗi loại N/2*log2(N)."""
        n = int(np.log2(N))
        return {"f_per_frame": N * n // 2, "g_per_frame": N * n // 2,
                "total_node_ops": N * n}

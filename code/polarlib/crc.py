"""CRC tuyến tính trên GF(2), cài đặt dạng ma trận sinh để vector hóa batch.

Mặc định CRC-11 của 3GPP NR (TS 38.212): g(D) = D^11 + D^10 + D^9 + D^5 + 1
=> poly = 0xE21 (gồm cả hệ số bậc cao nhất).
"""
from __future__ import annotations

import numpy as np

CRC11_POLY = 0xE21
CRC11_DEG = 11


def _polymod(v: int, poly: int, deg: int) -> int:
    while v.bit_length() > deg:
        shift = v.bit_length() - 1 - deg
        v ^= poly << shift
    return v


class CRC:
    """CRC hệ thống: remainder((x^deg) * m(x)) với m(x) từ bit MSB-first."""

    def __init__(self, k_data: int, poly: int = CRC11_POLY, deg: int = CRC11_DEG):
        self.k = int(k_data)
        self.poly = int(poly)
        self.deg = int(deg)
        M = np.zeros((self.k, self.deg), dtype=np.uint8)
        for i in range(self.k):
            v = 1 << (self.k - 1 - i + self.deg)
            r = _polymod(v, self.poly, self.deg)
            for j in range(self.deg):
                M[i, j] = (r >> (self.deg - 1 - j)) & 1
        self.M = M  # (k, deg)

    def remainder(self, u: np.ndarray) -> np.ndarray:
        """u: (B, k) uint8 -> (B, deg) uint8."""
        return (u.astype(np.uint8) @ self.M) % 2

    def attach(self, u: np.ndarray) -> np.ndarray:
        """(B, k) -> (B, k + deg): data || crc."""
        return np.concatenate([u.astype(np.uint8), self.remainder(u)], axis=1)

    def check(self, v: np.ndarray) -> np.ndarray:
        """v: (..., k + deg) -> bool (...,) True nếu CRC khớp."""
        data = v[..., : self.k]
        rem = (data.astype(np.uint8) @ self.M) % 2
        return np.all(rem == v[..., self.k:], axis=-1)

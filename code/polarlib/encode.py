"""Mã hóa polar theo thứ tự tự nhiên: x = u F^{\\otimes n} (không bit-reversal).

F^{\\otimes n} tự nghịch đảo trên GF(2) => polar_transform(polar_transform(u)) = u.
"""
from __future__ import annotations

import numpy as np


def polar_transform(u: np.ndarray) -> np.ndarray:
    """u: (B, N) uint8 -> x = u F^{\\otimes n}: (B, N) uint8."""
    x = u.astype(np.uint8).copy()
    B, N = x.shape
    s = 1
    while s < N:
        x = x.reshape(B, N // (2 * s), 2, s)
        x[:, :, 0, :] ^= x[:, :, 1, :]
        x = x.reshape(B, N)
        s *= 2
    return x


def assemble_u(bits: np.ndarray, info_set: np.ndarray, N: int) -> np.ndarray:
    """bits: (B, K_total) đặt vào các vị trí info_set (tăng dần), frozen = 0."""
    B = bits.shape[0]
    u = np.zeros((B, N), dtype=np.uint8)
    u[:, info_set] = bits.astype(np.uint8)
    return u


def encode(bits: np.ndarray, info_set: np.ndarray, N: int) -> np.ndarray:
    return polar_transform(assemble_u(bits, info_set, N))

"""Kênh BPSK + AWGN và quy đổi Eb/N0.

Quy ước: bit 0 -> +1, bit 1 -> -1. LLR = log P(y|0)/P(y|1) = 2y/sigma^2.
Eb/N0 tính trên BIT DỮ LIỆU (CRC tính là overhead):
    sigma^2 = 1 / (2 * R * 10^(EbN0_dB/10)),  R = K_data / N.
"""
from __future__ import annotations

import numpy as np


def ebn0_to_sigma(ebn0_db: float, rate: float) -> float:
    return float(np.sqrt(1.0 / (2.0 * rate * 10.0 ** (ebn0_db / 10.0))))


def awgn_llr(x: np.ndarray, sigma: float, rng: np.random.Generator):
    """x: (B, N) uint8 codeword. Trả về (llr (B,N) float32, y)."""
    s = 1.0 - 2.0 * x.astype(np.float32)
    y = s + sigma * rng.standard_normal(x.shape, dtype=np.float32)
    llr = (2.0 / (sigma * sigma)) * y
    return llr.astype(np.float32), y

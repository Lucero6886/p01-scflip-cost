"""Các metric xếp hạng vị trí flip cổ điển (baseline cho corrector học được).

- minllr_order: heuristic SC-Flip gốc (Afisiadis'14) — |Λ| tăng dần.
- dscf_order:   metric DSCF ω=1 (Chandesris–Savin–Declercq'18):
      M_α(i) = |Λ_i| + Σ_{j ∈ A, j ≤ i} (1/α)·ln(1 + e^{−α·|Λ_j|})
  Số hạng tổng phạt các vị trí đứng SAU nhiều bit tin cậy thấp (xác suất
  các bit trước đó đều đúng). α* ≈ 0.3 theo bài gốc. Khi α → ∞ số hạng
  tổng triệt tiêu (x>0) ⇒ DSCF hội tụ về min-|LLR| (có unit test).

Quy ước: đầu vào a_dec = |Λ^SC| trên information set theo THỨ TỰ GIẢI MÃ
(chỉ số info-rank); đầu ra là hoán vị info-rank xếp hạng ứng viên
(phần tử đầu = đáng ngờ nhất).
"""
from __future__ import annotations

import numpy as np


def minllr_order(a_dec: np.ndarray) -> np.ndarray:
    """a_dec: (B, K) -> (B, K) thứ tự |Λ| tăng dần (ổn định)."""
    return np.argsort(a_dec, axis=1, kind="stable")


def dscf_metric(a_dec: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Trả về M_α: (B, K); nhỏ = đáng ngờ."""
    a = a_dec.astype(np.float64)
    g = (1.0 / alpha) * np.log1p(np.exp(-alpha * a))     # (B, K)
    cum = np.cumsum(g, axis=1)                            # Σ_{j ≤ i} (bao gồm i)
    return a + cum


def dscf_order(a_dec: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    return np.argsort(dscf_metric(a_dec, alpha), axis=1, kind="stable")


def sequence_path_metric(u_hat: np.ndarray, dec_llr: np.ndarray) -> np.ndarray:
    """Path metric của MỘT quỹ đạo SC hoàn chỉnh (mọi vị trí, kể cả frozen):
        PM(u) = Σ_i softplus(−(1−2u_i)·λ_i)
    với λ_i là decision LLR dưới chính quỹ đạo đó (SCL path metric, L=1,
    quỹ đạo ép). Dùng để TỰ KIỂM không cần CRC: chọn min-PM giữa bản gốc
    và các bản flip (chọn lọc ML giữa số ít ứng viên tường minh).
    """
    t = (1.0 - 2.0 * u_hat.astype(np.float64)) * dec_llr.astype(np.float64)
    return np.sum(np.maximum(-t, 0.0) + np.log1p(np.exp(-np.abs(t))), axis=1)

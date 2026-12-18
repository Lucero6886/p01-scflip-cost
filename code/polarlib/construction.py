"""Polar code construction.

Quy ước chỉ số TỰ NHIÊN (không bit-reversal): x = u F^{\\otimes n},
F = [[1,0],[1,1]]. Với chỉ số i có biểu diễn nhị phân MSB->LSB, bit MSB = 0
ứng với nhánh f (check, kênh W^-) ở tầng ngoài cùng, bit = 1 ứng với nhánh
g (kênh W^+). Quy ước này nhất quán với encoder/decoder trong polarlib.

Hai phương pháp:
- construct_ga: Gaussian Approximation (Trifonov/Chung) trên BI-AWGN.
- construct_bhattacharyya: đệ quy tham số Bhattacharyya trên BEC
  (dùng kiểm chứng chéo và unit test).
"""
from __future__ import annotations

import numpy as np

_PHI_XMAX = 1.0e4
_PHI_XMIN = 1.0e-12


def _phi(x: np.ndarray) -> np.ndarray:
    """Xấp xỉ Chung của hàm phi(x) trong Gaussian Approximation."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = x < 10.0
    xs = np.maximum(x[small], _PHI_XMIN)
    out[small] = np.exp(-0.4527 * np.power(xs, 0.859) + 0.0218)
    xl = np.maximum(x[~small], 10.0)
    out[~small] = np.sqrt(np.pi / xl) * np.exp(-xl / 4.0) * (1.0 - 10.0 / (7.0 * xl))
    return np.clip(out, 0.0, 1.0)


def _phi_inv(y: np.ndarray) -> np.ndarray:
    """Nghịch đảo của _phi bằng chia đôi (phi giảm đơn điệu)."""
    y = np.asarray(y, dtype=np.float64)
    y = np.clip(y, _phi(np.array([_PHI_XMAX]))[0], _phi(np.array([_PHI_XMIN]))[0])
    lo = np.full_like(y, _PHI_XMIN)
    hi = np.full_like(y, _PHI_XMAX)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        too_high = _phi(mid) > y  # phi(mid) > y  =>  mid quá nhỏ
        lo = np.where(too_high, mid, lo)
        hi = np.where(too_high, hi, mid)
    return 0.5 * (lo + hi)


def ga_means(N: int, design_ebn0_db: float, rate: float) -> np.ndarray:
    """Mean LLR của N kênh phân cực theo GA, thứ tự chỉ số tự nhiên.

    sigma^2 = 1/(2*rate*10^(EbN0/10)); LLR kênh ~ N(2/sigma^2, 4/sigma^2).
    Đệ quy: prefix j -> (2j: check) m' = phi^{-1}(1-(1-phi(m))^2);
                       (2j+1: var)  m' = 2m.
    """
    n = int(np.log2(N))
    assert 2 ** n == N, "N phải là lũy thừa của 2"
    sigma2 = 1.0 / (2.0 * rate * 10.0 ** (design_ebn0_db / 10.0))
    m = np.array([2.0 / sigma2], dtype=np.float64)
    for _ in range(n):
        nxt = np.empty(2 * m.size, dtype=np.float64)
        nxt[0::2] = _phi_inv(1.0 - (1.0 - _phi(m)) ** 2)
        nxt[1::2] = np.minimum(2.0 * m, _PHI_XMAX)
        m = nxt
    return m


def construct_ga(N: int, K_total: int, design_ebn0_db: float, rate: float):
    """Trả về (info_set tăng dần, frozen_mask bool[N], means).

    K_total = số vị trí thông tin (đã gồm CRC nếu có).
    rate = tỷ lệ dùng để quy đổi Eb/N0 thiết kế (thường K_data/N).
    """
    m = ga_means(N, design_ebn0_db, rate)
    order = np.argsort(m, kind="stable")  # tăng dần theo độ tin cậy
    info_set = np.sort(order[N - K_total:])
    frozen_mask = np.ones(N, dtype=bool)
    frozen_mask[info_set] = False
    return info_set.astype(np.int64), frozen_mask, m


def construct_bhattacharyya(N: int, K_total: int, design_epsilon: float = 0.5):
    """Xây dựng theo tham số Bhattacharyya trên BEC(eps).

    z^- = 2z - z^2 (bit MSB = 0), z^+ = z^2 (bit = 1); z nhỏ = tin cậy.
    """
    n = int(np.log2(N))
    assert 2 ** n == N
    z = np.array([design_epsilon], dtype=np.float64)
    for _ in range(n):
        nxt = np.empty(2 * z.size, dtype=np.float64)
        nxt[0::2] = 2.0 * z - z ** 2
        nxt[1::2] = z ** 2
        z = nxt
    order = np.argsort(-z, kind="stable")  # giảm dần z: đầu là kém tin cậy
    frozen = order[: N - K_total]
    frozen_mask = np.zeros(N, dtype=bool)
    frozen_mask[frozen] = True
    info_set = np.sort(np.where(~frozen_mask)[0])
    return info_set.astype(np.int64), frozen_mask, z

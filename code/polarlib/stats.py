"""Thống kê paired cho so sánh decoder trên đúng cùng frame.

Các khoảng Clopper--Pearson riêng lẻ không kiểm định chênh lệch paired và
CI chồng nhau không chứng minh tương đương. Module này giữ bảng 2x2 của hai
outcome lỗi/đúng, cung cấp exact McNemar và percentile bootstrap cho hiệu
rủi ro paired. Bootstrap luôn nhận seed tường minh để tái lập.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PairedBinaryCounts:
    """Bảng paired với 0=đúng, 1=lỗi.

    ``n01``: A đúng/B lỗi (B xấu hơn); ``n10``: A lỗi/B đúng (B tốt hơn).
    Risk difference được định nghĩa ``risk(B) - risk(A)``.
    """

    n00: int
    n01: int
    n10: int
    n11: int

    def __post_init__(self):
        if min(self.n00, self.n01, self.n10, self.n11) < 0:
            raise ValueError("paired counts không được âm")

    @property
    def n(self) -> int:
        return self.n00 + self.n01 + self.n10 + self.n11

    @property
    def discordant(self) -> int:
        return self.n01 + self.n10

    @property
    def risk_a(self) -> float:
        return (self.n10 + self.n11) / self.n if self.n else float("nan")

    @property
    def risk_b(self) -> float:
        return (self.n01 + self.n11) / self.n if self.n else float("nan")

    @property
    def risk_difference(self) -> float:
        return (self.n01 - self.n10) / self.n if self.n else float("nan")

    def __add__(self, other: "PairedBinaryCounts") -> "PairedBinaryCounts":
        if not isinstance(other, PairedBinaryCounts):
            return NotImplemented
        return PairedBinaryCounts(self.n00 + other.n00,
                                  self.n01 + other.n01,
                                  self.n10 + other.n10,
                                  self.n11 + other.n11)

    def as_dict(self, prefix: str = "") -> dict[str, int]:
        return {f"{prefix}n00": self.n00, f"{prefix}n01": self.n01,
                f"{prefix}n10": self.n10, f"{prefix}n11": self.n11}


def paired_counts(error_a: np.ndarray, error_b: np.ndarray) -> PairedBinaryCounts:
    a = np.asarray(error_a, dtype=bool).ravel()
    b = np.asarray(error_b, dtype=bool).ravel()
    if a.shape != b.shape:
        raise ValueError("hai vector outcome phải cùng shape")
    return PairedBinaryCounts(
        n00=int(np.count_nonzero(~a & ~b)),
        n01=int(np.count_nonzero(~a & b)),
        n10=int(np.count_nonzero(a & ~b)),
        n11=int(np.count_nonzero(a & b)),
    )


def _log_binom_pmf(k: int, n: int) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) -
            math.lgamma(n - k + 1) - n * math.log(2.0))


def mcnemar_exact(counts: PairedBinaryCounts) -> float:
    """Exact two-sided McNemar p-value (binomial conditional, p=0.5)."""
    n = counts.discordant
    if n == 0:
        return 1.0
    m = min(counts.n01, counts.n10)
    logs = np.fromiter((_log_binom_pmf(k, n) for k in range(m + 1)),
                       dtype=np.float64, count=m + 1)
    peak = float(logs.max())
    cdf = math.exp(peak) * float(np.exp(logs - peak).sum())
    return min(1.0, 2.0 * cdf)


def paired_risk_difference_ci(counts: PairedBinaryCounts,
                              confidence: float = 0.95,
                              reps: int = 20000,
                              seed: int = 20261023) -> tuple[float, float]:
    """Percentile multinomial-bootstrap CI cho ``risk(B)-risk(A)``.

    Đây là CI paired tái lập, không phải exact CI. Manuscript phải ghi rõ
    phương pháp bootstrap, ``reps`` và ``seed``; equivalence margin phải được
    đăng ký trước, không được suy ra sau khi xem CI.
    """
    if counts.n <= 0:
        raise ValueError("cần ít nhất một paired observation")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence phải nằm trong (0,1)")
    if reps < 100:
        raise ValueError("reps phải >= 100")
    p = np.array([counts.n00, counts.n01, counts.n10, counts.n11],
                 dtype=np.float64) / counts.n
    rng = np.random.default_rng(seed)
    boot = rng.multinomial(counts.n, p, size=reps)
    delta = (boot[:, 1] - boot[:, 2]) / counts.n
    alpha = 1.0 - confidence
    lo, hi = np.quantile(delta, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def error_rates(bit_errors: int, frame_errors: int, frames: int,
                bits_per_frame: int) -> dict[str, float | int]:
    if frames <= 0 or bits_per_frame <= 0:
        raise ValueError("frames và bits_per_frame phải dương")
    if not (0 <= frame_errors <= frames):
        raise ValueError("frame_errors ngoài miền hợp lệ")
    total_bits = frames * bits_per_frame
    if not (0 <= bit_errors <= total_bits):
        raise ValueError("bit_errors ngoài miền hợp lệ")
    bler = frame_errors / frames
    return {"frames": frames, "bits_per_frame": bits_per_frame,
            "bit_errors": bit_errors, "frame_errors": frame_errors,
            "ber": bit_errors / total_bits, "bler": bler, "fer": bler}

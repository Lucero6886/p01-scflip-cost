"""src.neural — các thành phần học của bộ giải mã selective neural-assisted SC.

Kỷ luật chung: NumPy thuần (đếm MAC chính xác, sẵn sàng fixed-point GĐ8),
gradient kiểm chứng số học, seed cố định, mọi thống kê dùng sample_weight.
"""
from .failure_detector import (LogisticDetector, MLPDetector, fit_temperature,
                               weighted_metrics, weighted_roc, expected_calibration_error)  # noqa: F401

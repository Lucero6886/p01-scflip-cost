"""polarlib — thư viện nghiên cứu polar coding cho luận án.

Trục luận án: SC baseline -> SCL/CA-SCL reference -> SC error & reliability
analysis -> lightweight neural-assisted SC -> selective activation ->
fixed-point/quantization -> FPGA-ready -> ASIC-ready evaluation.

Module này cung cấp phần nền: construction, encode, CRC, kênh AWGN,
SC decoder (vector hóa theo batch, hỗ trợ flip), SCL/CA-SCL decoder,
và bộ đếm độ phức tạp phục vụ deployment-aware evaluation.
"""

from .construction import construct_ga, construct_bhattacharyya
from .encode import polar_transform, assemble_u, encode
from .crc import CRC, CRC11_POLY
from .channel import ebn0_to_sigma, awgn_llr
from .sc import SCDecoder
from .scl import SCLDecoder, select_path_ca
from .partial_recovery import CheckpointedSCDecoder, SCTrace, RecoveryStats
from .fixed_sc import FixedFormat, FixedSCDecoder, f_minsum_int, g_int
from .stats import (PairedBinaryCounts, paired_counts, mcnemar_exact,
                    paired_risk_difference_ci, error_rates)

__all__ = [
    "construct_ga", "construct_bhattacharyya",
    "polar_transform", "assemble_u", "encode",
    "CRC", "CRC11_POLY",
    "ebn0_to_sigma", "awgn_llr",
    "SCDecoder", "SCLDecoder", "select_path_ca",
    "CheckpointedSCDecoder", "SCTrace", "RecoveryStats",
    "FixedFormat", "FixedSCDecoder", "f_minsum_int", "g_int",
    "PairedBinaryCounts", "paired_counts", "mcnemar_exact",
    "paired_risk_difference_ci", "error_rates",
]

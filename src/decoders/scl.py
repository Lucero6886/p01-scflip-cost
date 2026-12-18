"""SCL baseline (pure SCL, không CRC) — adapter ổn định trên lõi đã kiểm chứng.

QUYẾT ĐỊNH THIẾT KẾ (giải thích trước, theo ràng buộc "không phá SC baseline",
"không tối ưu quá sớm"): thuật toán SCL KHÔNG được viết lại ở đây. Lõi nằm tại
code/polarlib/scl.py và đã qua ba tầng kiểm chứng độc lập:
  (i)  L = 1  ≡ SC từng bit;
  (ii) L ≥ 2^K ≡ ML brute-force trên (8,4), sai khác path metric < 1e-7;
  (iii) trùng 0/200 frame với một reference-SCL độc lập trên (16,12), L=4
        (pruning thực sự hoạt động).
File này chỉ cung cấp API "pure SCL" đúng đặc tả baseline: frozen bit không
split (chỉ cộng penalty); information bit split 0/1; giữ L path tốt nhất theo
path metric miền LLR; XUẤT PATH CÓ METRIC TỐT NHẤT (không dùng CRC — CA-SCL
là cấu hình tham chiếu khác, đã có ở experiments/run_baseline.py).
"""
from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "code"))

import numpy as np

from polarlib.scl import SCLDecoder, select_path_ca  # lõi đã kiểm chứng


class SCLBaseline:
    """Pure SCL: decode(llr) -> (data_bits (B, K), diag)."""

    def __init__(self, N: int, frozen_mask: np.ndarray, info_set: np.ndarray,
                 L: int, mode: str = "exact"):
        self.core = SCLDecoder(N, frozen_mask, L=L, mode=mode)
        self.info_set = np.asarray(info_set)
        self.L = int(L)
        self.N = int(N)

    def decode(self, llr: np.ndarray):
        U, PM, _ = self.core.decode(llr)
        data, diag = select_path_ca(U, PM, self.info_set, crc=None)
        diag["pm_best"] = PM[np.arange(PM.shape[0]), diag["sel"]]
        return data, diag

    # chi phí phục vụ deployment-aware evaluation (đối chiếu công thức giải tích)
    @property
    def ops(self):
        return self.core.ops

    def analytic_ops(self):
        return SCLDecoder.analytic_ops(self.N, self.L, len(self.info_set))

"""CA-SCL baseline — adapter trọn quy trình trên lõi đã kiểm chứng.

Quy trình chuẩn (đúng đặc tả):
    msg (K_msg) → append CRC (K_crc) → đặt K_total bit vào information set
    → polar encode → BPSK–AWGN → SCL decode (L path) → lấy list candidates
    → CRC check từng candidate → nếu có candidate PASS: chọn candidate có
    path metric TỐT NHẤT trong nhóm pass; nếu KHÔNG có: chọn path metric
    tốt nhất toàn cục (fallback — đã sửa F3, chọn đúng min-PM).

Kế toán bit: xem src/utils/crc.py (K_msg / K_crc / K_total).
Construction: GA với K_total vị trí thông tin; R_data = K_msg/N dùng cho
quy đổi Eb/N0 (CRC là overhead). Lõi SCL: code/polarlib/scl.py (đã kiểm
chứng ≡ ML brute-force và ≡ reference SCL độc lập).
"""
from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "code"))
sys.path.insert(0, str(_ROOT))

import numpy as np

from polarlib import construct_ga, encode as polar_encode
from polarlib.scl import SCLDecoder, select_path_ca
from src.utils.crc import make_crc


class CASCLBaseline:
    def __init__(self, N: int, k_msg: int, crc_name: str = "crc8", L: int = 4,
                 design_ebn0_db: float = 2.0, mode: str = "exact"):
        self.N = int(N)
        self.crc = make_crc(crc_name, k_msg)
        self.k_msg = self.crc.k_msg
        self.k_crc = self.crc.k_crc
        self.k_total = self.crc.k_total
        assert self.k_total < N, "K_total phải nhỏ hơn N"
        self.rate_data = self.k_msg / N          # Eb quy trên bit THẬT
        self.info_set, self.frozen_mask, _ = construct_ga(
            N, self.k_total, design_ebn0_db, self.rate_data)
        assert len(self.info_set) == self.k_total
        self.core = SCLDecoder(N, self.frozen_mask, L=L, mode=mode)
        self.L = int(L)

    # ---------------- phía phát ----------------
    def encode_frame(self, msg: np.ndarray) -> np.ndarray:
        """msg: (B, K_msg) -> codeword x: (B, N)."""
        v = self.crc.attach(msg)                  # (B, K_total) = [msg || crc]
        return polar_encode(v, self.info_set, self.N)

    # ---------------- phía thu ----------------
    def decode(self, llr: np.ndarray):
        """llr: (B, N) -> (msg_hat (B, K_msg), diag).

        diag: sel (path được chọn), crc_pass_any, ok (B, L),
              fallback_minpm (frame không path nào pass CRC).
        """
        U, PM, _ = self.core.decode(llr)
        msg_hat, diag = select_path_ca(U, PM, self.info_set, crc=self.crc,
                                       k_data=self.k_msg)
        return msg_hat, diag

    @property
    def ops(self):
        return self.core.ops

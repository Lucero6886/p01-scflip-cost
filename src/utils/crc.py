"""CRC append/check với kế toán bit TƯỜNG MINH — adapter trên lõi polarlib.crc.CRC.

QUY ƯỚC KẾ TOÁN (cố định toàn repo, dùng đúng tên biến này ở mọi nơi):
    K_msg   = số bit thông tin THẬT (message).
    K_crc   = số bit CRC (bậc đa thức).
    K_total = K_msg + K_crc = số VỊ TRÍ THÔNG TIN trên mã polar
              (information set của construction phải chứa đúng K_total chỉ số).
    Khung truyền:  u[information_set] = [ msg (K_msg) || crc(msg) (K_crc) ]
                   theo chỉ số information set TĂNG DẦN.
    Năng lượng:    Eb quy trên bit THẬT => R_data = K_msg / N; CRC là overhead
                   (trả giá cả năng lượng lẫn vị trí kênh) — xem AUDIT.md F4.

CRC được hiện thực dạng MA TRẬN SINH trên GF(2) (nhân ma trận theo lô) — phần
dư của m(x)·x^deg theo g(x), không init/xorout/reflection (quy ước học thuật,
KHÔNG phải CRC giao thức byte). Kiểm chứng đối chiếu thanh ghi LFSR độc lập
trong code/tests/test_crc.py.
"""
from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "code"))

from polarlib.crc import CRC as _CoreCRC  # lõi đã kiểm chứng (A9: uint8-parity an toàn)

# Danh mục đa thức hỗ trợ (poly gồm CẢ hệ số bậc cao nhất)
CRC_TABLE = {
    "crc4":  dict(poly=0x13,  deg=4,  desc="CRC-4-ITU: D^4 + D + 1"),
    "crc8":  dict(poly=0x107, deg=8,  desc="CRC-8 (I.432.1): D^8 + D^2 + D + 1"),
    "crc11": dict(poly=0xE21, deg=11, desc="CRC-11 3GPP NR: D^11+D^10+D^9+D^5+1"),
}


class CRCCodec(_CoreCRC):
    """polarlib.CRC + thuộc tính kế toán tường minh K_msg/K_crc/K_total."""

    def __init__(self, k_msg: int, name: str):
        spec = CRC_TABLE[name]
        super().__init__(k_data=k_msg, poly=spec["poly"], deg=spec["deg"])
        self.name = name
        self.desc = spec["desc"]

    @property
    def k_msg(self) -> int:
        return self.k          # alias lõi: k = số bit dữ liệu

    @property
    def k_crc(self) -> int:
        return self.deg

    @property
    def k_total(self) -> int:
        return self.k + self.deg

    # attach(msg (B, K_msg)) -> (B, K_total)   [kế thừa lõi]
    # check(v (..., K_total)) -> bool (...)    [kế thừa lõi]


def make_crc(name: str, k_msg: int) -> CRCCodec:
    if name not in CRC_TABLE:
        raise ValueError(f"CRC không hỗ trợ: {name} (có: {list(CRC_TABLE)})")
    return CRCCodec(k_msg, name)

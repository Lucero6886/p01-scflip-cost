"""Test CRC (append/check, kế toán K, chọn path CA) — đối chiếu LFSR độc lập.
Chạy: python3 tests/test_crc.py (từ code/) hoặc đường dẫn tuyệt đối."""
import sys, pathlib
_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))          # code/
sys.path.insert(0, str(_HERE.parents[2]))          # repo root

import numpy as np

from polarlib import ebn0_to_sigma, awgn_llr
from polarlib.scl import select_path_ca
from src.utils.crc import make_crc, CRC_TABLE
from src.decoders.cascl import CASCLBaseline


def _crc_lfsr_ref(bits, poly_int, deg):
    """Hiện thực tham chiếu ĐỘC LẬP: thanh ghi dịch LFSR xử lý từng bit
    (phần dư của m(x)·x^deg theo g(x), không init/xorout/reflection)."""
    reg = 0
    mask = (1 << deg) - 1
    taps = poly_int & mask
    for b in bits:
        fb = ((reg >> (deg - 1)) & 1) ^ int(b)
        reg = (reg << 1) & mask
        if fb:
            reg ^= taps
    return np.array([(reg >> (deg - 1 - j)) & 1 for j in range(deg)],
                    dtype=np.uint8)


def test_matrix_equals_lfsr_reference():
    rng = np.random.default_rng(21)
    for name, spec in CRC_TABLE.items():
        for k in (10, 64, 512):
            crc = make_crc(name, k)
            u = rng.integers(0, 2, (50, k), dtype=np.uint8)
            r_mat = crc.remainder(u)
            r_ref = np.stack([_crc_lfsr_ref(row, spec["poly"], spec["deg"])
                              for row in u])
            assert np.array_equal(r_mat, r_ref), (name, k)


def test_attach_check_and_single_bit_detection():
    rng = np.random.default_rng(22)
    for name in ("crc4", "crc8"):
        crc = make_crc(name, 32)
        u = rng.integers(0, 2, (40, 32), dtype=np.uint8)
        v = crc.attach(u)
        assert v.shape == (40, crc.k_total)
        assert crc.check(v).all()
        # phát hiện MỌI lỗi 1 bit (poly có >= 2 hệ số): exhaustive từng vị trí
        for pos in range(crc.k_total):
            v2 = v.copy()
            v2[:, pos] ^= 1
            assert not crc.check(v2).any(), (name, pos)


def test_k_accounting():
    crc4 = make_crc("crc4", 64)
    assert (crc4.k_msg, crc4.k_crc, crc4.k_total) == (64, 4, 68)
    crc8 = make_crc("crc8", 512)
    assert (crc8.k_msg, crc8.k_crc, crc8.k_total) == (512, 8, 520)
    dec = CASCLBaseline(N=128, k_msg=64, crc_name="crc8", L=4)
    assert dec.k_total == 72 and len(dec.info_set) == 72
    assert dec.rate_data == 64 / 128


def test_ca_selection_rules():
    """(a) có path pass: chọn min-PM TRONG NHÓM PASS;
       (b) không path nào pass: chọn min-PM toàn cục (fallback F3)."""
    B, L, N = 2, 4, 8
    rng = np.random.default_rng(23)
    U = rng.integers(0, 2, (B, L, N), dtype=np.uint8)
    PM = np.array([[3.0, 1.0, 2.0, 5.0],
                   [0.5, 0.4, 0.3, 0.2]], dtype=np.float32)

    class _FakeCRC:
        k = 4
        def __init__(self, table):
            self.table = table
        def check(self, v):
            return self.table

    # (a) frame 0: pass = {path 0, path 2} -> chọn path 2 (PM 2.0 < 3.0,
    #     dù path 1 có PM 1.0 nhỏ hơn nhưng KHÔNG pass);
    #     frame 1: pass = {path 0} -> chọn path 0 dù PM lớn nhất nhóm.
    ok = np.array([[True, False, True, False],
                   [True, False, False, False]])
    _, diag = select_path_ca(U, PM, np.arange(N), crc=_FakeCRC(ok), k_data=4)
    assert diag["sel"].tolist() == [2, 0]
    assert diag["crc_pass_any"].tolist() == [True, True]
    # (b) không path nào pass -> đúng argmin PM toàn cục
    ok0 = np.zeros((B, L), dtype=bool)
    _, diag = select_path_ca(U, PM, np.arange(N), crc=_FakeCRC(ok0), k_data=4)
    assert diag["sel"].tolist() == [1, 3]
    assert diag["fallback_minpm"].all()


def test_cascl_noiseless_roundtrip():
    rng = np.random.default_rng(24)
    for crc_name in ("crc4", "crc8"):
        dec = CASCLBaseline(N=128, k_msg=64, crc_name=crc_name, L=4)
        msg = rng.integers(0, 2, (16, 64), dtype=np.uint8)
        x = dec.encode_frame(msg)
        llr0 = (20.0 * (1 - 2 * x.astype(np.float32))).astype(np.float32)
        out, diag = dec.decode(llr0)
        assert np.array_equal(out, msg), crc_name
        assert diag["crc_pass_any"].all()


def test_cascl_beats_pure_minpm_selection_at_noise():
    """Sanity: CA (CRC-8) chọn qua CRC phải không tệ hơn chọn min-PM thuần
    trên CÙNG list ứng viên (cùng một lần decode)."""
    dec = CASCLBaseline(N=128, k_msg=64, crc_name="crc8", L=4)
    rng = np.random.default_rng(25)
    msg = rng.integers(0, 2, (2000, 64), dtype=np.uint8)
    x = dec.encode_frame(msg)
    llr, _ = awgn_llr(x, ebn0_to_sigma(2.5, 0.5), rng)
    U, PM, _ = dec.core.decode(llr)
    ca, _ = select_path_ca(U, PM, dec.info_set, crc=dec.crc, k_data=64)
    pure, _ = select_path_ca(U, PM, dec.info_set, crc=None, k_data=64)
    fer_ca = float(np.mean(np.any(ca != msg, axis=1)))
    fer_pure = float(np.mean(np.any(pure != msg, axis=1)))
    assert fer_ca <= fer_pure + 1e-9, (fer_ca, fer_pure)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

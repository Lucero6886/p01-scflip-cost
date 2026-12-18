"""Test nhỏ, nhanh cho SCL baseline (chạy: python3 tests/test_scl_small.py từ code/;
hoặc qua đường dẫn tuyệt đối). Bổ sung cho test_polar.py — không thay thế."""
import sys, pathlib
_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))          # code/
sys.path.insert(0, str(_HERE.parents[2]))          # repo root (src.*)

import numpy as np

from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder
from src.decoders import SCLBaseline


def test_l1_equals_sc():
    N, K = 64, 32
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(11)
    bits = rng.integers(0, 2, (200, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr, _ = awgn_llr(x, ebn0_to_sigma(1.5, 0.5), rng)
    u_sc, _ = SCDecoder(N, frozen).decode(llr)
    d, _ = SCLBaseline(N, frozen, info, L=1).decode(llr)
    assert np.array_equal(d, u_sc[:, info])


def test_lfull_equals_ml_bruteforce():
    N, K, L = 8, 4, 16     # L >= 2^K: SCL không bao giờ prune => phải trùng ML
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(12)
    bits = rng.integers(0, 2, (400, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr, _ = awgn_llr(x, ebn0_to_sigma(1.0, 0.5), rng)
    allb = ((np.arange(16)[:, None] >> np.arange(K)[None, :]) & 1).astype(np.uint8)
    allcw = encode(allb, info, N)
    t = (1 - 2 * allcw[None].astype(np.float64)) * llr[:, None, :].astype(np.float64)
    metric = np.sum(np.maximum(-t, 0) + np.log1p(np.exp(-np.abs(t))), axis=2)
    ml = allb[np.argmin(metric, axis=1)]
    d, _ = SCLBaseline(N, frozen, info, L=L).decode(llr)
    assert np.array_equal(d, ml)


def test_fer_monotonic_in_L():
    """FER phải không tăng khi L tăng (trên cùng một batch nhiễu cố định)."""
    N, K = 64, 32
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(13)
    bits = rng.integers(0, 2, (3000, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr, _ = awgn_llr(x, ebn0_to_sigma(2.0, 0.5), rng)
    fers = []
    for L in (1, 2, 4, 8):
        d, _ = SCLBaseline(N, frozen, info, L=L).decode(llr)
        fers.append(float(np.mean(np.any(d != bits, axis=1))))
    # cho phép nhiễu thống kê nhỏ giữa mức liền kề, nhưng xu hướng phải giảm
    assert fers[1] <= fers[0] + 1e-9, fers
    assert fers[2] <= fers[1] + 5e-3, fers
    assert fers[3] <= fers[2] + 5e-3, fers
    assert fers[3] < fers[0], fers


def test_frozen_never_split():
    """Mọi path trong list phải có bit 0 tại MỌI vị trí frozen."""
    N, K = 32, 16
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(14)
    bits = rng.integers(0, 2, (64, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr, _ = awgn_llr(x, ebn0_to_sigma(1.0, 0.5), rng)
    dec = SCLBaseline(N, frozen, info, L=4)
    U, PM, _ = dec.core.decode(llr)
    assert np.all(U[:, :, frozen] == 0)


def test_noiseless_all_L():
    N, K = 128, 64
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(15)
    bits = rng.integers(0, 2, (16, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr0 = (20.0 * (1 - 2 * x.astype(np.float32))).astype(np.float32)
    for L in (2, 4, 8):
        d, _ = SCLBaseline(N, frozen, info, L=L).decode(llr0)
        assert np.array_equal(d, bits), L


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

"""Unit tests kiểm chứng polarlib. Chạy: python -m pytest tests/ -q  (hoặc python tests/test_polar.py)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from polarlib import (construct_ga, construct_bhattacharyya, polar_transform,
                      assemble_u, encode, CRC, ebn0_to_sigma, awgn_llr,
                      SCDecoder, SCLDecoder, select_path_ca)


def test_transform_involution():
    rng = np.random.default_rng(0)
    u = rng.integers(0, 2, (16, 256), dtype=np.uint8)
    assert np.array_equal(polar_transform(polar_transform(u)), u)


def test_bhattacharyya_n8():
    # Ví dụ kinh điển: N=8, K=4, BEC(0.5) -> frozen {0,1,2,4}, info {3,5,6,7}
    info, frozen, _ = construct_bhattacharyya(8, 4, 0.5)
    assert set(info.tolist()) == {3, 5, 6, 7}, info


def test_ga_n8_matches_classic():
    info, frozen, m = construct_ga(8, 4, design_ebn0_db=2.0, rate=0.5)
    assert set(info.tolist()) == {3, 5, 6, 7}, (info, m)


def test_crc_attach_check():
    rng = np.random.default_rng(1)
    crc = CRC(k_data=64)
    u = rng.integers(0, 2, (32, 64), dtype=np.uint8)
    v = crc.attach(u)
    assert v.shape == (32, 75)
    assert crc.check(v).all()
    v2 = v.copy()
    v2[:, 10] ^= 1
    assert not crc.check(v2).any()


def test_sc_noiseless():
    N, K = 64, 32
    info, frozen, _ = construct_ga(N, K, 2.0, K / N)
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, (64, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr = (20.0 * (1 - 2 * x.astype(np.float32))).astype(np.float32)
    dec = SCDecoder(N, frozen)
    u_hat, _ = dec.decode(llr)
    assert np.array_equal(u_hat[:, info], bits)


def test_sc_flip_changes_bit():
    N, K = 32, 16
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, (8, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr = (20.0 * (1 - 2 * x.astype(np.float32))).astype(np.float32)
    dec = SCDecoder(N, frozen)
    flip = np.full(8, int(info[0]), dtype=np.int64)
    u_hat, _ = dec.decode(llr, flip_pos=flip)
    assert (u_hat[:, info[0]] == (bits[:, 0] ^ 1)).all()


def test_scl_l1_equals_sc():
    N, K = 128, 64
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(4)
    bits = rng.integers(0, 2, (200, K), dtype=np.uint8)
    x = encode(bits, info, N)
    sigma = ebn0_to_sigma(1.5, K / N)
    llr, _ = awgn_llr(x, sigma, rng)
    sc = SCDecoder(N, frozen)
    u_sc, _ = sc.decode(llr)
    scl = SCLDecoder(N, frozen, L=1)
    U, PM, _ = scl.decode(llr)
    assert np.array_equal(U[:, 0, :], u_sc)


def test_scl_noiseless_and_gain():
    N, K = 128, 64
    crc = CRC(k_data=K)
    Kt = K + crc.deg
    info, frozen, _ = construct_ga(N, Kt, 2.0, K / N)
    rng = np.random.default_rng(5)
    B = 400
    bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
    v = crc.attach(bits)
    x = encode(v, info, N)
    # noiseless
    llr0 = (20.0 * (1 - 2 * x[:8].astype(np.float32))).astype(np.float32)
    scl = SCLDecoder(N, frozen, L=4)
    U, PM, _ = scl.decode(llr0)
    data, diag = select_path_ca(U, PM, info, crc)
    assert np.array_equal(data, bits[:8])
    # noisy: CA-SCL8 phải tốt hơn SC rõ rệt tại 2.5 dB
    sigma = ebn0_to_sigma(2.5, K / N)
    llr, _ = awgn_llr(x, sigma, rng)
    sc = SCDecoder(N, frozen)
    u_sc, _ = sc.decode(llr)
    fer_sc = float(np.mean(np.any(u_sc[:, info][:, :K] != bits, axis=1)))
    scl8 = SCLDecoder(N, frozen, L=8)
    U, PM, _ = scl8.decode(llr)
    data, diag = select_path_ca(U, PM, info, crc)
    fer_scl = float(np.mean(np.any(data != bits, axis=1)))
    assert fer_scl < fer_sc, (fer_sc, fer_scl)


def test_encoder_decoder_consistency_xhat():
    # x_hat của path đúng phải bằng codeword phát khi noiseless
    N, K = 64, 32
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(6)
    bits = rng.integers(0, 2, (4, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr = (20.0 * (1 - 2 * x.astype(np.float32))).astype(np.float32)
    scl = SCLDecoder(N, frozen, L=2)
    U, PM, xh = scl.decode(llr)
    sel = np.argmin(PM, axis=1)
    assert np.array_equal(xh[np.arange(4), sel], x)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

"""Boundary và equivalence tests cho fixed-point min-sum SC MVP."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from polarlib import (FixedFormat, FixedSCDecoder, SCDecoder, construct_ga,
                      encode, f_minsum_int, g_int)


def test_quantization_rounding_and_saturation():
    fmt = FixedFormat(width=4, frac=2)  # code [-8, 7], LSB=0.25
    x = np.array([0.125, 0.375, -0.125, -0.375, 9.0, -9.0])
    q, sat = fmt.quantize(x)
    assert np.array_equal(q, np.array([0, 2, 0, -2, 7, -8], dtype=np.int32))
    assert sat == 2


def test_integer_f_g_golden_boundaries():
    fmt = FixedFormat(width=4, frac=0)
    a = np.array([-8, -3, 0, 7], dtype=np.int32)
    b = np.array([-8, 5, -4, 7], dtype=np.int32)
    f, sf = f_minsum_int(a, b, fmt)
    # (+8) không biểu diễn được nên saturate thành +7.
    assert np.array_equal(f, np.array([7, -3, 0, 7], dtype=np.int32))
    assert sf == 1
    g0, sg0 = g_int(a, b, np.zeros(4, dtype=np.uint8), fmt)
    g1, sg1 = g_int(a, b, np.ones(4, dtype=np.uint8), fmt)
    assert np.array_equal(g0, np.array([-8, 2, -4, 7], dtype=np.int32))
    assert np.array_equal(g1, np.array([0, 7, -4, 0], dtype=np.int32))
    assert sg0 == 2 and sg1 == 1


def test_fixed_sc_noiseless_roundtrip_and_counts():
    N, K = 64, 32
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(80)
    bits = rng.integers(0, 2, (32, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr = 20.0 * (1.0 - 2.0 * x.astype(np.float64))
    dec = FixedSCDecoder(N, frozen, FixedFormat(width=8, frac=2))
    u, _ = dec.decode(llr)
    assert np.array_equal(u[:, info], bits)
    ana = dec.analytic_ops(N)
    assert dec.ops["f"] == 32 * ana["f_per_frame"]
    assert dec.ops["g"] == 32 * ana["g_per_frame"]
    assert dec.ops["sat_input"] == 0  # ±20 vẫn nằm trong Q8.2 [-32, 31.75]


def test_high_precision_matches_float_minsum_on_safe_vectors():
    N, K = 32, 16
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(81)
    bits = rng.integers(0, 2, (24, K), dtype=np.uint8)
    x = encode(bits, info, N)
    # Biên lớn, không gần tie; Q16.8 không saturation.
    llr = (7.5 * (1.0 - 2.0 * x.astype(np.float64))).astype(np.float32)
    uf, _ = SCDecoder(N, frozen, mode="minsum").decode(llr)
    ui, _ = FixedSCDecoder(N, frozen, FixedFormat(16, 8)).decode(llr)
    assert np.array_equal(ui, uf)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

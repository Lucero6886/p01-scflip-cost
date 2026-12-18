"""Test flip metrics (DSCF baseline). Chạy: python3 tests/test_flip_metrics.py"""
import sys, pathlib
_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))

import numpy as np

from polarlib.flip_metrics import (minllr_order, dscf_order, dscf_metric,
                                   sequence_path_metric)
from polarlib.features import (build_candidates_and_features_v2,
                               build_candidates_v2, build_features_v2)


def test_dscf_converges_to_minllr_at_large_alpha():
    rng = np.random.default_rng(61)
    a = rng.uniform(0.05, 12.0, (200, 64))
    assert np.array_equal(dscf_order(a, alpha=1e6), minllr_order(a))


def test_dscf_penalizes_late_positions():
    # Hai vị trí cùng |Λ|: vị trí đứng SAU nhiều bit yếu phải bị phạt (M lớn hơn
    # phần chênh do cumsum), tức metric tại i tăng theo tiền tố yếu.
    a = np.array([[5.0, 0.1, 0.1, 0.1, 1.0, 5.0, 5.0, 1.0]])
    M = dscf_metric(a, alpha=0.3)[0]
    assert M[7] > M[4]          # cùng |Λ|=1.0 nhưng index 7 sau nhiều bit yếu hơn
    # và thứ hạng ứng viên đầu phải là một trong các bit yếu 0.1
    assert dscf_order(a, alpha=0.3)[0, 0] in (1, 2, 3)


def test_sequence_pm_prefers_true_codeword():
    # PM của quỹ đạo đúng phải nhỏ hơn quỹ đạo sai trên frame noiseless
    from polarlib import construct_ga, encode, SCDecoder
    N, K = 64, 32
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(62)
    bits = rng.integers(0, 2, (8, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr0 = (8.0 * (1 - 2 * x.astype(np.float32))).astype(np.float32)
    dec = SCDecoder(N, frozen)
    u0, d0 = dec.decode(llr0)
    pm0 = sequence_path_metric(u0, d0)
    flip = np.full(8, int(info[3]), dtype=np.int64)      # ép flip sai 1 bit
    u1, d1 = dec.decode(llr0, flip_pos=flip)
    pm1 = sequence_path_metric(u1, d1)
    assert (pm1 > pm0).all()


def test_v2_unified_builder_matches_legacy_and_contains_dscf_top8():
    rng = np.random.default_rng(88)
    a = rng.uniform(0.01, 8.0, size=(7, 64)).astype(np.float32)
    ga = np.linspace(0.1, 20.0, 64)
    cand_old = build_candidates_v2(a, C=32, n_dscf=8, alpha=0.3)
    feat_old = build_features_v2(a, cand_old, ga, alpha=0.3)
    cand, feat = build_candidates_and_features_v2(a, ga, 32, 8, 0.3)
    assert np.array_equal(cand, cand_old)
    assert np.array_equal(feat, feat_old)
    top8 = dscf_order(a, 0.3)[:, :8]
    assert np.all((top8[:, :, None] == cand[:, None, :]).any(axis=2))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

"""Tests cho paired decoder statistics."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from polarlib.stats import (PairedBinaryCounts, error_rates, mcnemar_exact,
                            paired_counts, paired_risk_difference_ci)


def test_paired_counts_orientation_and_delta():
    a = np.array([0, 0, 1, 1, 1], dtype=bool)
    b = np.array([0, 1, 0, 1, 0], dtype=bool)
    c = paired_counts(a, b)
    assert c == PairedBinaryCounts(n00=1, n01=1, n10=2, n11=1)
    assert c.risk_difference == -0.2


def test_mcnemar_known_extreme_and_symmetry():
    c = PairedBinaryCounts(90, 0, 10, 0)
    assert abs(mcnemar_exact(c) - 2.0 / 1024.0) < 1e-15
    swapped = PairedBinaryCounts(c.n00, c.n10, c.n01, c.n11)
    assert mcnemar_exact(c) == mcnemar_exact(swapped)
    assert mcnemar_exact(PairedBinaryCounts(100, 0, 0, 0)) == 1.0


def test_paired_bootstrap_is_seeded_and_contains_estimate():
    c = PairedBinaryCounts(800, 40, 100, 60)
    ci1 = paired_risk_difference_ci(c, reps=2000, seed=7)
    ci2 = paired_risk_difference_ci(c, reps=2000, seed=7)
    assert ci1 == ci2
    assert ci1[0] <= c.risk_difference <= ci1[1]


def test_error_rates_keep_fer_bler_alias():
    r = error_rates(bit_errors=7, frame_errors=3, frames=100,
                    bits_per_frame=64)
    assert r["ber"] == 7 / 6400
    assert r["bler"] == r["fer"] == 0.03


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

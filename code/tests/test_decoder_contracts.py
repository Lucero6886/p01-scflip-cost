"""Contract tests cho mode validation và complexity counters."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from polarlib import SCDecoder, SCLDecoder, construct_ga


def test_decoder_mode_is_not_silent():
    _, frozen, _ = construct_ga(8, 4, 2.0, 0.5)
    for cls, args in ((SCDecoder, (8, frozen)), (SCLDecoder, (8, frozen, 2))):
        try:
            cls(*args, mode="minsum-typo")
        except ValueError:
            pass
        else:
            raise AssertionError(f"{cls.__name__} phải từ chối mode sai")


def test_scl_analytic_pm_and_sort_counts_match_runtime():
    N, K, L = 8, 4, 2
    _, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    dec = SCLDecoder(N, frozen, L)
    llr = np.linspace(-3.0, 3.0, N, dtype=np.float32)[None, :]
    dec.decode(llr)
    expected = SCLDecoder.analytic_ops(N, L, K)
    assert dec.ops["pm"] == expected["pm_updates_per_frame"]
    assert dec.ops["sorts"] == expected["sorts_per_frame"]
    assert dec.ops["f"] == expected["f_per_frame"]
    assert dec.ops["g"] == expected["g_per_frame"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

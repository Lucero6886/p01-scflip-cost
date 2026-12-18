"""Equivalence tests cho checkpointed partial SC recovery."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from polarlib import (CheckpointedSCDecoder, SCDecoder, awgn_llr,
                      construct_ga, ebn0_to_sigma, encode)
from polarlib.flip_metrics import sequence_path_metric


def _case(N: int, mode: str, seed: int):
    K = N // 2
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    rng = np.random.default_rng(seed)
    B = 19
    bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
    x = encode(bits, info, N)
    llr, _ = awgn_llr(x, ebn0_to_sigma(1.5, 0.5), rng)
    retry = CheckpointedSCDecoder(N, frozen, mode=mode)
    trace = retry.decode_with_trace(llr)
    pick = rng.integers(0, K, B)
    flip = info[pick]
    flip[0] = -1
    full = SCDecoder(N, frozen, mode=mode)
    u_ref, d_ref = full.decode(llr, flip_pos=flip)
    u_got, d_got, stats = retry.recover(trace, flip)
    assert np.array_equal(u_got, u_ref)
    assert np.array_equal(d_got, d_ref)
    prefix = np.arange(N)[None, :] < flip[:, None]
    assert np.array_equal(u_got[prefix], trace.base_u[prefix])
    assert np.allclose(sequence_path_metric(u_got, d_got),
                       sequence_path_metric(u_ref, d_ref), rtol=0, atol=0)
    assert stats.retried_frames == B - 1
    assert 0 <= stats.node_ops <= stats.full_retry_node_ops
    assert stats.saved_node_ops >= 0
    assert trace.cache_bytes == B * N * (int(np.log2(N)) + 1)
    assert not trace.base_u.flags.writeable
    return trace, retry, info


def test_partial_matches_full_exact():
    for N in (8, 32, 128):
        _case(N, "exact", 100 + N)


def test_partial_matches_full_minsum():
    for N in (8, 32, 128):
        _case(N, "minsum", 200 + N)


def test_sentinel_and_late_flip_reduce_ops():
    trace, retry, info = _case(128, "exact", 999)
    B = trace.llr.shape[0]
    none = np.full(B, -1, dtype=np.int64)
    u0, d0, st0 = retry.recover(trace, none)
    assert np.array_equal(u0, trace.base_u)
    assert np.array_equal(d0, trace.base_dec_llr)
    assert st0.node_ops == 0 and st0.restored_bytes == 0
    late = np.full(B, info[-1], dtype=np.int64)
    _, _, st = retry.recover(trace, late)
    assert st.node_ops < st.full_retry_node_ops
    assert st.restored_subtrees > 0


def test_trace_contract_and_frozen_rejection():
    trace, retry, info = _case(32, "exact", 321)
    frozen_pos = int(np.flatnonzero(retry.frozen)[0])
    bad = np.full(trace.llr.shape[0], frozen_pos, dtype=np.int64)
    try:
        retry.recover(trace, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("frozen flip phải bị từ chối")
    try:
        SCDecoder(8, np.zeros(8, dtype=bool), mode="typo")
    except ValueError:
        pass
    else:
        raise AssertionError("mode typo phải bị từ chối")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

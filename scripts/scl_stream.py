"""SCL thuần (không CRC, chọn đường có PM nhỏ nhất) trên một luồng khung BẤT KỲ — bản tổng quát của
scl_same_stream.py cho EXP-023 (29/11/2026): mã (N, K) tuỳ chọn, hạt giống tuỳ chọn, chạy từng phần rồi ghép.

Dùng SCLDecoderLazy (scripts/scl_fast.py) — cùng phép tính với polarlib.scl.SCLDecoder, đã kiểm trùng từng bit;
mỗi lần chạy lại kiểm thêm 200 khung đầu của phần đang chạy với bộ giải mã GỐC (kết cục khung phải trùng).

Luồng: rng = default_rng(SEED…); mỗi lô 1000 khung: bits = rng.integers(0, 2, (B, K)); llr = awgn_llr(encode(bits), σ, rng)
— đúng thứ tự rút số của regime_study.py / gate_study.py / gate_control_study.py, nên "khung thứ k" là cùng một khung.

    python3 scripts/scl_stream.py --N 1024 --K 512 --design 2.0 --L 2 --snr 3.0 --seed 93001 1024 512 3 --frames 800000 \
            --tag 20261129 --part 0 400000
    python3 scripts/scl_stream.py … --merge
Kết quả (tệp MỚI): results/gate_control/scl_N<N>_K<K>_L<L>_snr<s>_seed<SEED0>_<tag>.npz (+ .json)
"""
from __future__ import annotations
import argparse, json, sys, time, pathlib, platform
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr
from polarlib.scl import SCLDecoder
from scl_fast import SCLDecoderLazy

OUT = ROOT / "results" / "gate_control"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True); ap.add_argument("--K", type=int, required=True); ap.add_argument("--design", type=float, required=True)
    ap.add_argument("--L", type=int, default=2); ap.add_argument("--snr", type=float, required=True)
    ap.add_argument("--seed", type=int, nargs="+", required=True); ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--part", type=int, nargs=2, default=None); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(); N, K = a.N, a.K; OUT.mkdir(parents=True, exist_ok=True)
    stem = str(OUT / f"scl_N{N}_K{K}_L{a.L}_snr{a.snr:g}_seed{a.seed[0]}_{a.tag}".replace(".", "p"))
    if a.merge:
        segs, el, src = [], 0.0, []
        for f in sorted(pathlib.Path(stem).parent.glob(pathlib.Path(stem).name + "_part*.npz")):
            z = np.load(f); segs.append((int(z["start"]), int(z["stop"]), z["wrong"].astype(bool))); el += float(z["elapsed"]); src.append(f.name)
        segs.sort(key=lambda t: t[0]); pos, out = 0, []
        for a0, b0, w0 in segs:
            assert a0 == pos and w0.size == b0 - a0, (a0, pos); out.append(w0); pos = b0
        assert pos == a.frames, (pos, a.frames)
        wrong = np.concatenate(out); np.savez_compressed(stem + ".npz", wrong=np.packbits(wrong), frames=np.int64(a.frames))
        pathlib.Path(stem + ".json").write_text(json.dumps(dict(N=N, K=K, design_ebn0_db=a.design, L=a.L, snr=a.snr, frames=int(a.frames),
            frame_errors=int(wrong.sum()), fer=float(wrong.mean()), stream=f"default_rng({a.seed}), batch 1000", selection="minimum path metric, no CRC",
            decoder="SCLDecoderLazy (bit-identical to polarlib.scl.SCLDecoder; scl_fast.py --selftest)", merged_from=src, elapsed_s=round(el, 1),
            env=dict(python=platform.python_version(), numpy=np.__version__)), indent=1), encoding="utf-8")
        print(f"# merged {pathlib.Path(stem).name}: {int(wrong.sum())}/{a.frames} = {wrong.mean():.6f} [{el:.0f}s]"); return
    A0, B0 = a.part if a.part else (0, a.frames); assert 0 <= A0 < B0 <= a.frames and A0 % 1000 == 0
    info, frozen, _ = construct_ga(N, K, a.design, K / N); dec = SCLDecoderLazy(N, frozen, a.L); sigma = ebn0_to_sigma(a.snr, K / N)
    rng = np.random.default_rng(a.seed); done = 0; t0 = time.perf_counter(); wp = []; checked = False
    while done < B0:
        B = min(1000, a.frames - done); bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), sigma, rng)                 # luôn sinh để giữ đúng luồng
        if done >= A0:
            U, PM, _ = dec.decode(llr); w = np.any(U[np.arange(B), np.argmin(PM, axis=1)][:, info] != bits, axis=1)
            if not checked:                                                    # đối chiếu 200 khung đầu với bộ giải mã gốc
                U0, PM0, _ = SCLDecoder(N, frozen, a.L).decode(llr[:200])
                assert np.array_equal(U0, U[:200]) and np.array_equal(PM0, PM[:200]), "SCLDecoderLazy lệch bộ gốc"; checked = True
            wp.append(w[: B0 - done])
            if (done // 1000) % 50 == 0:
                print(f"  ({N},{K}) L={a.L} {a.snr} dB part {A0}-{B0}: {done + B} FER {np.concatenate(wp).mean():.6f} [{time.perf_counter() - t0:.0f}s]", flush=True)
        done += B
    w = np.concatenate(wp); np.savez(stem + f"_part{A0}_{B0}.npz", wrong=w, start=A0, stop=B0, elapsed=time.perf_counter() - t0)
    print(f"# saved part {A0}-{B0}: {int(w.sum())}/{w.size} [{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()

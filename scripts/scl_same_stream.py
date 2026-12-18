"""SCL thuần (không CRC, chọn đường có PM nhỏ nhất) trên ĐÚNG các khung của Bảng I (luồng 91001)
— để ghép cặp với các bộ giải mã có cổng (EXP-021, 28/11/2026). Lưu kết cục từng khung.

    python3 scripts/scl_same_stream.py --L 2 --snr 2.0 --tag 20261128 [--max-frames 50000]
    python3 scripts/scl_same_stream.py --L 2 --snr 3.0 --tag 20261128b --part 0 200000        (song song; rồi --merge)
Kết quả (tệp MỚI): results/regime_study/scl_N1024_K512_L<L>_snr<s>_<tag>.npz (+ .json). Chạy lại thì nối tiếp.
"""
from __future__ import annotations
import argparse, json, sys, time, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr
from polarlib.scl import SCLDecoder
from regime_study import FROZEN, SEED, OUT


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--L", type=int, required=True); ap.add_argument("--snr", type=float, required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--max-frames", type=int, default=None, dest="max_frames")
    ap.add_argument("--part", type=int, nargs=2, default=None, metavar=("START", "STOP"),
                    help="chỉ giải các khung [START, STOP) của luồng (để chạy song song); ghi tệp _part<START>_<STOP>.npz")
    ap.add_argument("--merge", action="store_true", help="ghép các tệp _part… (và --reuse nếu có) thành tệp kết quả cuối")
    ap.add_argument("--reuse", default=None, help="tệp .npz kết quả đã có (cùng L, cùng SNR, cùng luồng) dùng cho các khung đầu khi --merge")
    args = ap.parse_args()
    N, K = 1024, 512
    grid = FROZEN[(N, K)]; idx = next(i for i, (s, _) in enumerate(grid) if abs(s - args.snr) < 1e-9)
    n_frames = min(grid[idx][1], args.max_frames) if args.max_frames else grid[idx][1]
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5); dec = SCLDecoder(N, frozen, args.L); sigma = ebn0_to_sigma(args.snr, 0.5)
    stem = str(OUT / f"scl_N{N}_K{K}_L{args.L}_snr{args.snr:g}_{args.tag}".replace(".", "p")); ck = pathlib.Path(stem + ".ckpt.npz")
    if args.merge:                                   # ghép các phần đã chạy song song — không giải mã gì
        segs = []; el = 0.0; src = []
        if args.reuse:
            z = np.load(args.reuse); n0 = int(z["frames"]); segs.append((0, n0, np.unpackbits(z["wrong"])[:n0].astype(bool))); src.append(pathlib.Path(args.reuse).name)
        for f in sorted(pathlib.Path(stem).parent.glob(pathlib.Path(stem).name + "_part*.npz")):
            z = np.load(f); segs.append((int(z["start"]), int(z["stop"]), z["wrong"].astype(bool))); el += float(z["elapsed"]); src.append(f.name)
        segs.sort(key=lambda t: t[0]); pos = 0; out = []
        for a0, b0, w0 in segs:
            assert a0 == pos and w0.size == b0 - a0, (a0, pos); out.append(w0); pos = b0
        assert pos == n_frames, (pos, n_frames)
        wrong = np.concatenate(out)
        np.savez_compressed(stem + ".npz", wrong=np.packbits(wrong), frames=np.int64(n_frames))
        pathlib.Path(stem + ".json").write_text(json.dumps(dict(N=N, K=K, L=args.L, snr=args.snr, frames=int(n_frames), frame_errors=int(wrong.sum()),
            fer=float(wrong.mean()), stream=f"default_rng([{SEED}, {N}, {idx}]), batch 1000", selection="minimum path metric, no CRC",
            merged_from=src, elapsed_s=round(el, 1)), indent=1), encoding="utf-8")
        print(f"# merged {pathlib.Path(stem).name}: {int(wrong.sum())}/{n_frames} = {wrong.mean():.5f} from {src}"); return
    if args.part:
        A0, B0 = args.part; assert 0 <= A0 < B0 <= n_frames and A0 % 1000 == 0
        rng = np.random.default_rng([SEED, N, idx]); done = 0; t0 = time.perf_counter(); wp = []
        while done < B0:
            B = min(1000, n_frames - done)
            bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
            llr, _ = awgn_llr(encode(bits, info, N), sigma, rng)      # luôn sinh để giữ đúng luồng
            if done >= A0:
                U, PM, _ = dec.decode(llr); uh = U[np.arange(B), np.argmin(PM, axis=1)][:, info]
                wp.append(np.any(uh != bits, axis=1)[: B0 - done])
                if (done // 1000) % 20 == 0:
                    print(f"  L={args.L} {args.snr} dB part {A0}-{B0}: {done + B} FER {np.concatenate(wp).mean():.5f}", flush=True)
            done += B
        w = np.concatenate(wp); np.savez(stem + f"_part{A0}_{B0}.npz", wrong=w, start=A0, stop=B0, elapsed=time.perf_counter() - t0)
        print(f"# saved part {A0}-{B0}: {int(w.sum())}/{w.size} [{time.perf_counter() - t0:.0f}s]"); return
    wrong = np.zeros(0, dtype=bool); el0 = 0.0
    if ck.exists():
        z = np.load(ck); wrong = z["wrong"]; el0 = float(z["elapsed"])
    rng = np.random.default_rng([SEED, N, idx]); done = 0; t0 = time.perf_counter()
    while done < n_frames:
        B = min(1000, n_frames - done)
        bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), sigma, rng)          # luôn sinh để giữ đúng luồng
        if done + B > wrong.size:
            U, PM, _ = dec.decode(llr)
            best = np.argmin(PM, axis=1)
            uh = U[np.arange(B), best][:, info]
            wrong = np.concatenate([wrong, np.any(uh != bits, axis=1)])
            np.savez(ck, wrong=wrong, elapsed=el0 + time.perf_counter() - t0)
            if (wrong.size // 1000) % 10 == 0:
                print(f"  L={args.L} {args.snr} dB {wrong.size}/{n_frames} FER {wrong.mean():.5f}", flush=True)
        done += B
    el = el0 + time.perf_counter() - t0
    np.savez_compressed(stem + ".npz", wrong=np.packbits(wrong), frames=np.int64(n_frames))
    pathlib.Path(stem + ".json").write_text(json.dumps(dict(N=N, K=K, L=args.L, snr=args.snr, frames=int(n_frames), frame_errors=int(wrong.sum()),
        fer=float(wrong.mean()), stream=f"default_rng([{SEED}, {N}, {idx}]), batch 1000", selection="minimum path metric, no CRC",
        elapsed_s=round(el, 1)), indent=1), encoding="utf-8")
    ck.unlink()
    print(f"# saved {pathlib.Path(stem).name}: {int(wrong.sum())}/{n_frames} = {wrong.mean():.5f} [{el:.0f}s]")


if __name__ == "__main__":
    main()

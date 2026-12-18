"""EXP-025 (04/12/2026) — đối chứng SCL-2 trên ĐÚNG các khung của Bảng I với path metric (PM) cộng dồn ở độ chính xác kép.

scl_tie_diagnosis.py cho thấy hai lượt lệch của phép kiểm đồng nhất thức là do PM cộng dồn ở float32. Script này đo ảnh hưởng
đó lên chính đối chứng của bài: giải lại mọi khung của luồng thử 91001 bằng CÙNG thuật toán SCL-2 (nhân chính xác, LLR float32)
nhưng PM cộng dồn ở float64, rồi so từng khung với kết cục đã lưu của EXP-021/022 (PM float32):
    results/regime_study/scl_N1024_K512_L2_snr{1p5,2}_20261128.npz, …snr{2p5,3}_20261128b.npz   (chỉ ĐỌC)

    python3 scripts/scl_double_pm_baseline.py --snr 2.0 --tag 20261204
    python3 scripts/scl_double_pm_baseline.py --merge --tag 20261204
Kết quả: results/external_xcheck/scl2_double_pm_snr<…>_<tag>.json (+ .npz cờ sai từng khung), scl2_double_pm_<tag>.json.
"""
from __future__ import annotations
import argparse, json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr
from scl_xcheck import N, K, DESIGN, SEED, GRID, OUT
from scl_tie_diagnosis import decode_dt

RS = ROOT / "results" / "regime_study"
STORED = {1.5: ("scl_N1024_K512_L2_snr1p5_20261128.npz", 30000), 2.0: ("scl_N1024_K512_L2_snr2_20261128.npz", 150000),
          2.5: ("scl_N1024_K512_L2_snr2p5_20261128b.npz", 200000), 3.0: ("scl_N1024_K512_L2_snr3_20261128b.npz", 400000)}
stag = lambda s: f"{s:g}".replace(".", "p")


def run(snr, tag):
    fn, n = STORED[snr]; z = np.load(RS / fn); assert int(z["frames"]) == n; old = np.unpackbits(z["wrong"])[:n].astype(bool)
    info, frozen, _ = construct_ga(N, K, DESIGN, K / N); frozen = np.asarray(frozen, dtype=bool); rng = np.random.default_rng([SEED, N, GRID[snr]])
    new = np.zeros(n, dtype=bool); sel_gap = np.zeros(n, dtype=np.float64); t0 = time.perf_counter(); sig = ebn0_to_sigma(snr, K / N)
    for c in range(0, n, 1000):                                    # đúng thứ tự rút số của mọi script (lô 1000: bit rồi nhiễu)
        bits = rng.integers(0, 2, (1000, K), dtype=np.uint8); llr, _ = awgn_llr(encode(bits, info, N), sig, rng)
        U, PM, _ = decode_dt(frozen, 2, llr, np.float32, np.float64); ip = np.argmin(PM, axis=1)
        new[c:c + 1000] = np.any(U[np.arange(1000), ip][:, info] != bits, axis=1); sel_gap[c:c + 1000] = np.abs(PM[:, 0] - PM[:, 1])
        if (c // 1000) % 20 == 19:
            print(f"  {snr} dB {c + 1000}/{n} [{time.perf_counter() - t0:.0f} s] lỗi {int(new[:c + 1000].sum())} (đã lưu {int(old[:c + 1000].sum())})", flush=True)
    diff = np.nonzero(new != old)[0]
    res = dict(purpose="EXP-025: SCL-2 (exact kernel, float32 LLRs) on the frames of Table I with the path metric accumulated in double precision",
               snr=snr, frames=n, stream=f"default_rng([{SEED}, {N}, {GRID[snr]}])", stored_file=f"regime_study/{fn}",
               frame_errors_float32_pm=int(old.sum()), frame_errors_float64_pm=int(new.sum()), frames_with_different_outcome=int(diff.size),
               wrong_only_with_float32_pm=int((old & ~new).sum()), wrong_only_with_float64_pm=int((new & ~old).sum()),
               different_frames=[dict(frame_index=int(i), wrong_float32_pm=bool(old[i]), wrong_float64_pm=bool(new[i]), pm_gap_float64=float(sel_gap[i])) for i in diff],
               frames_with_pm_gap_below_1e_3=int((sel_gap < 1e-3).sum()), smallest_pm_gap_float64=float(sel_gap.min()),
               elapsed_s=round(time.perf_counter() - t0, 1), classification="MEASURED")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"scl2_double_pm_snr{stag(snr)}_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(OUT / f"scl2_double_pm_snr{stag(snr)}_{tag}.npz", wrong=np.packbits(new), frames=np.int64(n))
    print(json.dumps({k: v for k, v in res.items() if k not in ("purpose",)}))


def merge(tag):
    pts = {f"{s:g}": json.loads((OUT / f"scl2_double_pm_snr{stag(s)}_{tag}.json").read_text(encoding="utf-8")) for s in STORED}
    res = dict(purpose="EXP-025: effect of double-precision path-metric accumulation on the SCL-2 baseline of P01 (frames of Table I)",
               frames=sum(p["frames"] for p in pts.values()), frames_with_different_outcome=sum(p["frames_with_different_outcome"] for p in pts.values()),
               max_abs_change_of_error_count=max(abs(p["frame_errors_float64_pm"] - p["frame_errors_float32_pm"]) for p in pts.values()),
               points={k: {f: p[f] for f in ("frames", "frame_errors_float32_pm", "frame_errors_float64_pm", "frames_with_different_outcome", "wrong_only_with_float32_pm",
                                              "wrong_only_with_float64_pm", "frames_with_pm_gap_below_1e_3", "smallest_pm_gap_float64", "different_frames")} for k, p in pts.items()},
               classification="MEASURED")
    (OUT / f"scl2_double_pm_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8"); print(json.dumps(res, indent=1)[:1500])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--snr", type=float); ap.add_argument("--merge", action="store_true"); ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    merge(a.tag) if a.merge else run(a.snr, a.tag)

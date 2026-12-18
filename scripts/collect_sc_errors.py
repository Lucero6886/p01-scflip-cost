"""Thu thập dataset lỗi SC — phục vụ failure detector + correction mask predictor.

    python3 scripts/collect_sc_errors.py             # toàn bộ (~1-2 phút)
    python3 scripts/collect_sc_errors.py --only n128

THIẾT KẾ CHỐNG LEAK: train/val/test là BA STREAM MÔ PHỎNG ĐỘC LẬP với ba seed
khác nhau (41001/41002/41003) — noise và message không bao giờ trùng giữa các
split theo cách xây dựng (mạnh hơn chia một pool sau khi mô phỏng).

KIỂM SOÁT DUNG LƯỢNG: (i) float16 cho LLR; (ii) bit đóng gói packbits;
(iii) frame ĐÚNG được subsample thích nghi với xác suất ~ratio×FER — trọng số
sample_weight (tot_ok/kept_ok) ghi lại để mọi thống kê không chệch;
(iv) llr_ch tại N=1024 chỉ lưu cho frame LỖI (cột llr_ch_mask).

FER "thật" đo trên TOÀN BỘ stream (trước subsample) + CI CP95 và được đối
chiếu tự động với mốc v0.1-sc-baseline (CI phải giao nhau).

Nhất quán nội tại: assert frame_error ≡ any(u_hat XOR u_true) ngay lúc thu.
"""
from __future__ import annotations

import argparse, csv, json, sys, time, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import beta as _beta

from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder

SPEC = {
    "construction": "GA, design Eb/N0 = 2.0 dB (hợp đồng v0.1-sc-baseline)",
    "design_ebn0_db": 2.0,
    "tau_list": [0.5, 1.0, 2.0],        # ngưỡng low-reliability; tau chính = 1.0
    "quantiles": [0.05, 0.10, 0.25, 0.50],
    "keep_correct_ratio": 1.5,
    "splits": {"train": {"seed": 41001, "frac": 0.70},
               "val":   {"seed": 41002, "frac": 0.15},
               "test":  {"seed": 41003, "frac": 0.15}},
    "configs": {
        "n128":  {"N": 128, "K": 64, "snrs": [2.0, 2.5, 3.0],
                  "frames_total": {"2": 40000, "2.5": 40000, "3": 60000},
                  "batch": 4000, "store_llr_ch": "all"},
        "n1024": {"N": 1024, "K": 512, "snrs": [1.5, 2.0, 2.5],
                  "frames_total": {"1.5": 12000, "2": 25000, "2.5": 50000},
                  "batch": 1500, "store_llr_ch": "errors_only"},
    },
    "version": "sc-error-dataset-v1",
}

FEATURE_NAMES = (["min_abs_dec_llr", "mean_abs_dec_llr", "std_abs_dec_llr"] +
                 [f"n_low_tau{t:g}" for t in SPEC["tau_list"]] +
                 [f"q{int(100 * q)}_abs_dec_llr" for q in SPEC["quantiles"]] +
                 ["min_abs_llr_ch", "mean_abs_llr_ch"])


def cp_ci(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else float(_beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def build_features(a_dec: np.ndarray, a_ch: np.ndarray) -> np.ndarray:
    """a_dec: (B, K) |Λ^SC| trên info set; a_ch: (B, N) |L| kênh -> (B, D)."""
    cols = [a_dec.min(1), a_dec.mean(1), a_dec.std(1)]
    cols += [(a_dec < t).sum(1).astype(np.float32) for t in SPEC["tau_list"]]
    qs = np.quantile(a_dec, SPEC["quantiles"], axis=1)
    cols += [qs[i] for i in range(len(SPEC["quantiles"]))]
    cols += [a_ch.min(1), a_ch.mean(1)]
    return np.stack(cols, axis=1).astype(np.float32)


def collect_one(cfg, snr, si, split, out_dir):
    N, K = cfg["N"], cfg["K"]
    rate = K / N
    info, frozen, _ = construct_ga(N, K, SPEC["design_ebn0_db"], rate)
    dec = SCDecoder(N, frozen)
    sp = SPEC["splits"][split]
    n_frames = int(cfg["frames_total"][f"{snr:g}"] * sp["frac"])
    rng = np.random.default_rng([sp["seed"], N, si])
    sigma = ebn0_to_sigma(snr, rate)
    keep_p = 1.0
    sim = err = kept_ok = tot_ok = 0
    A = {k: [] for k in ("llr", "lm", "dec", "uh", "ut", "lab", "idx", "ft")}
    t0 = time.perf_counter()
    while sim < n_frames:
        B = min(cfg["batch"], n_frames - sim)
        bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        x = encode(bits, info, N)
        llr, _ = awgn_llr(x, sigma, rng)
        u_hat, dllr = dec.decode(llr)
        uh_info = u_hat[:, info]
        e = uh_info ^ bits
        lab = e.any(axis=1)
        assert np.array_equal(lab, (uh_info != bits).any(axis=1))
        a_dec = np.abs(dllr[:, info])
        feats = build_features(a_dec, np.abs(llr))
        idx_all = sim + np.arange(B)
        keep = lab.copy()
        ok_pos = np.where(~lab)[0]
        keep[ok_pos[rng.random(ok_pos.size) < keep_p]] = True
        err += int(lab.sum()); tot_ok += int((~lab).sum())
        kept_ok += int((keep & ~lab).sum()); sim += B
        keep_p = min(1.0, SPEC["keep_correct_ratio"] * max(err / sim, 1e-4))
        k = np.where(keep)[0]
        if cfg["store_llr_ch"] == "all":
            lm = np.ones(k.size, dtype=bool)
            A["llr"].append(llr[k].astype(np.float16))
        else:
            lm = lab[k]
            A["llr"].append(llr[k][lm].astype(np.float16))
        A["lm"].append(lm)
        A["dec"].append(a_dec[k].astype(np.float16))
        A["uh"].append(np.packbits(uh_info[k], axis=1))
        A["ut"].append(np.packbits(bits[k], axis=1))
        A["lab"].append(lab[k].astype(np.uint8))
        A["idx"].append(idx_all[k].astype(np.int32))
        A["ft"].append(feats[k])
    el = time.perf_counter() - t0
    lab_all = np.concatenate(A["lab"])
    w_ok = tot_ok / max(kept_ok, 1)
    weight = np.where(lab_all == 1, 1.0, w_ok).astype(np.float32)
    lo, hi = cp_ci(err, sim)
    meta = dict(N=N, K=K, R=rate, snr_db=snr, split=split, split_seed=sp["seed"],
                rng_policy=f"default_rng([{sp['seed']}, {N}, {si}])",
                construction=SPEC["construction"], version=SPEC["version"],
                tau_list=SPEC["tau_list"], tau_main=1.0,
                quantiles=SPEC["quantiles"], feature_names=FEATURE_NAMES,
                frames_simulated=sim, frame_errors_stream=err,
                fer_stream=err / sim, fer_ci95=[lo, hi],
                correct_total=tot_ok, correct_kept=kept_ok,
                correct_weight=round(w_ok, 4),
                store_llr_ch=cfg["store_llr_ch"], elapsed_s=round(el, 1))
    out = out_dir / f"sc_errors_N{N}_K{K}_snr{snr:g}_{split}.npz"
    np.savez_compressed(
        out,
        llr_ch=(np.concatenate(A["llr"]) if A["llr"] else
                np.zeros((0, N), np.float16)),
        llr_ch_mask=np.concatenate(A["lm"]),
        dec_llr_abs_info=np.concatenate(A["dec"]),
        u_hat_info_packed=np.concatenate(A["uh"]),
        u_true_info_packed=np.concatenate(A["ut"]),
        frame_error=lab_all,
        features=np.concatenate(A["ft"]),
        sample_weight=weight,
        frame_idx=np.concatenate(A["idx"]),
        meta=json.dumps(meta, ensure_ascii=False))
    mb = out.stat().st_size / 1e6
    print(f"  {out.name}: sim={sim} err={err} kept={lab_all.size} "
          f"FER={err/sim:.3e} [{lo:.2e},{hi:.2e}]  ({mb:.1f} MB)", flush=True)
    return meta, out


def check_vs_frozen_baseline(meta_rows):
    """CI của FER stream phải giao CI của mốc v0.1 (cùng cấu hình, cùng SNR)."""
    ok_all = True
    for m in meta_rows:
        if m["split"] != "train":
            continue
        ref = ROOT / "results" / "sc_baseline" / f"sc_N{m['N']}_K{m['K']}.csv"
        if not ref.exists():
            continue
        for r in csv.DictReader(open(ref)):
            if abs(float(r["ebn0_db"]) - m["snr_db"]) < 1e-9:
                lo1, hi1 = m["fer_ci95"]
                lo2, hi2 = float(r["fer_ci95_lo"]), float(r["fer_ci95_hi"])
                overlap = (lo1 <= hi2) and (lo2 <= hi1)
                status = "KHỚP" if overlap else "LỆCH!"
                print(f"  đối chiếu mốc v0.1 P({m['N']},{m['K']}) @{m['snr_db']}dB: "
                      f"dataset [{lo1:.2e},{hi1:.2e}] vs mốc [{lo2:.2e},{hi2:.2e}] → {status}")
                ok_all &= overlap
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["n128", "n1024", "all"], default="all")
    args = ap.parse_args()
    out_dir = ROOT / "results" / "sc_error_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [k for k in SPEC["configs"] if args.only in ("all", k)]
    all_meta = []
    print(f"=== THU THẬP DATASET LỖI SC — {SPEC['version']} ===")
    for ck in keys:
        cfg = SPEC["configs"][ck]
        for split in SPEC["splits"]:
            for si, snr in enumerate(cfg["snrs"]):
                m, _ = collect_one(cfg, snr, si, split, out_dir)
                all_meta.append(m)
    print("Đối chiếu FER stream với mốc v0.1-sc-baseline:")
    ok = check_vs_frozen_baseline(all_meta)
    with open(out_dir / "collection_summary.csv", "w", newline="") as fh:
        cols = ["N", "K", "R", "snr_db", "split", "split_seed",
                "frames_simulated", "frame_errors_stream", "fer_stream",
                "fer_ci95", "correct_total", "correct_kept", "correct_weight",
                "store_llr_ch", "elapsed_s"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for m in all_meta:
            w.writerow(m)
    print(f"=== HOÀN TẤT ({'ĐỐI CHIẾU KHỚP' if ok else 'CÓ LỆCH — KIỂM TRA!'}) ===")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

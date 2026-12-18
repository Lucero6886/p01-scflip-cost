"""Quét SNR đầy đủ vòng kín selective v2 (GĐ7 → số liệu Pareto cho bài A).

Giao thức:
- Stream tươi seed 91001, rng độc lập MỖI ĐIỂM: default_rng([91001, N, idx]);
  batch cố định 3000/1000 (ghi meta — tái lập bit-exact cần seed + batch).
- Cổng deployment CỐ ĐỊNH toàn dải SNR: LR + Platt + η pooled (đúng như đã
  triển khai; không tinh chỉnh theo SNR — kiểm tra tính tổng quát hóa).
  Các điểm NGOÀI dải huấn luyện detector/ranker (train pool: N=128 {2.0,2.5,3.0},
  N=1024 {1.5,2.0,2.5}) là kiểm tra NGOẠI SUY — cột in_train_range đánh dấu.
- 3 phương pháp flip: min-|Λ| / DSCF α=0.3 / NN ranker v2 (v1b đã bị v2 thay,
  không quét lại); tự kiểm min-PM; T ∈ {1,2,4} (cùng chi phí đo).
- Thống kê: CI Clopper–Pearson 95% NGAY TRONG CSV cho fer_sc và fer_end;
  cờ low_stat = FE(fer_end) < 100 (không nối đường, marker rỗng khi vẽ).
- Chi phí: cost_multiplier = [SC·(1+act·T) + det + act·(phụ phí phương pháp)]/SC.
- Ghi CSV + meta TĂNG DẦN SAU MỖI ĐIỂM (kỷ luật D10).

    python3 scripts/sweep_selective_snr.py            # ~15–20 phút cả hai N
"""
from __future__ import annotations

import csv, json, sys, time, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from scipy.stats import beta as _beta

from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder
from polarlib.features import build_candidates_and_features_v2
from polarlib.flip_metrics import minllr_order, dscf_order, sequence_path_metric
from polarlib.mlp import MLPRanker
from polarlib.stats import PairedBinaryCounts, mcnemar_exact, paired_counts
from src.neural.failure_detector import _sigmoid
from src.utils.sc_error_dataset import load_split
from eval_selective_v2 import prep_detector, SNRS_POOL, D
from collect_sc_errors import build_features as det_features

OUT = ROOT / "results" / "selective_v2"
SEED = 91001
T_LIST = [1, 2, 4]
METHODS = ("minllr", "dscf", "nn2")
GRIDS = {128: [(1.5, 40000), (2.0, 60000), (2.5, 100000), (3.0, 200000), (3.5, 400000)],
         1024: [(1.5, 30000), (2.0, 150000), (2.5, 200000), (3.0, 400000)]}
TRAIN_POOL = {128: (2.0, 3.0), 1024: (1.5, 2.5)}       # [min, max] dải huấn luyện


def cp_ci(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else float(_beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def eta_per_snr(det, pa, pb, N, K):
    """η_s nhỏ nhất đạt recall ≥ 0.99 trên val TẠI TỪNG SNR (Platt giữ pooled).

    Triển khai: bảng tra η(SNR) — máy thu luôn có ước lượng SNR (giả định
    chuẩn của mọi hệ adaptive). SNR ngoài dải val dùng điểm val GẦN NHẤT
    (ngoại suy bậc 0 — ghi rõ trong meta/report).
    """
    tab = {}
    for snr in SNRS_POOL[N]:
        ds = load_split(D, N, K, snr, "val")
        y = ds.frame_error.astype(float)
        w = ds.sample_weight
        p = _sigmoid(pa * det.logits(ds.features) + pb)
        best = None
        for eta in np.unique(np.round(p, 6)):
            act = p > eta
            rec = w[act & (y == 1)].sum() / w[y == 1].sum()
            if rec >= 0.99:
                cand = (float(w[act].sum() / w.sum()), float(eta))
                if best is None or cand < best:
                    best = cand
        tab[snr] = best[1]
    return tab


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=["pooled", "per-snr"], default="pooled")
    ap.add_argument("--methods", default="minllr,dscf,nn2")
    ap.add_argument("--out", default="selective_sweep")
    ap.add_argument("--only-N", type=int, choices=[128, 1024], default=None,
                    dest="only_n")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="giới hạn frame mỗi điểm cho smoke test; dùng --out riêng")
    args = ap.parse_args()
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    OUT.mkdir(parents=True, exist_ok=True)
    rows, meta = [], {}
    for N in (128, 1024):
        if args.only_n is not None and N != args.only_n:
            continue
        if args.max_frames is not None and args.max_frames <= 0:
            raise ValueError("--max-frames phải dương")
        K = N // 2
        rate = 0.5
        info, frozen, ga_m = construct_ga(N, K, 2.0, rate)
        ga_info = ga_m[info]
        dec = SCDecoder(N, frozen)
        det, (pa, pb), eta, dmeta = prep_detector(N, K)
        ranker2, z2 = MLPRanker.load(ROOT / "results" / "models" / f"corrector_v2_N{N}.npz")
        mu2, sd2 = z2["mu"], z2["sd"]
        C2, ND2, AL2 = int(z2["C"]), int(z2["n_dscf"]), float(z2["alpha"])
        sc_ops = N * int(np.log2(N))                    # f+g mỗi frame
        extra = {"minllr": 0.0, "dscf": float(K),       # K softplus (LUT)
                 "nn2": float(K + ranker2.macs_per_frame(C2))}
        batch = 3000 if N == 128 else 1000
        etas = eta_per_snr(det, pa, pb, N, K) if args.gate == "per-snr" else None
        meta[f"N{N}"] = dict(**dmeta, seed=SEED, batch=batch, T_list=T_LIST,
                             methods=list(methods), gate=args.gate,
                             eta_table=etas, grid=GRIDS[N],
                             train_pool=TRAIN_POOL[N], sc_ops=sc_ops,
                             ranker2_params=int(ranker2.param_count()),
                             ranker2_macs=int(ranker2.macs_per_frame(C2)),
                             schema_version=2,
                             paired_reference="SC vs method on identical frames",
                             cost_scope="operation-count proxy; excludes feature/sort/PM/memory/control")
        for idx, (snr, n_frames) in enumerate(GRIDS[N]):
            if args.max_frames is not None:
                n_frames = min(n_frames, args.max_frames)
            if etas is not None:
                eta_pt = etas[min(etas, key=lambda s: abs(s - snr))]
            else:
                eta_pt = eta
            rng = np.random.default_rng([SEED, N, idx])
            sigma = ebn0_to_sigma(snr, rate)
            stats = {m: {T: dict(err=0, bit_err=0, rescue=0, harm=0,
                                 n00=0, n01=0, n10=0, n11=0)
                         for T in T_LIST}
                     for m in methods}
            frames = sc_err = bit_err_sc = act_n = missed_err = 0
            inactive_bit_err = inactive_correct = inactive_wrong = 0
            t0 = time.perf_counter()
            while frames < n_frames:
                B = min(batch, n_frames - frames)
                bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
                x = encode(bits, info, N)
                llr, _ = awgn_llr(x, sigma, rng)
                u0, d0 = dec.decode(llr)
                bit_wrong0 = u0[:, info] != bits
                wrong = np.any(bit_wrong0, axis=1)
                sc_err += int(wrong.sum())
                bit_err_sc += int(bit_wrong0.sum())
                a_dec = np.abs(d0[:, info])
                fx = det_features(a_dec, np.abs(llr))
                act = _sigmoid(pa * det.logits(fx) + pb) > eta_pt
                act_n += int(act.sum())
                missed_err += int((wrong & ~act).sum())
                inactive = ~act
                inactive_bit_err += int(bit_wrong0[inactive].sum())
                inactive_wrong += int(wrong[inactive].sum())
                inactive_correct += int(inactive.sum() - wrong[inactive].sum())
                idxa = np.where(act)[0]
                frames += B
                if idxa.size == 0:
                    continue
                aD = a_dec[idxa]
                pm0 = sequence_path_metric(u0[idxa], d0[idxa])
                orders = {}
                if "minllr" in methods:
                    orders["minllr"] = minllr_order(aD)[:, :max(T_LIST)]
                if "dscf" in methods:
                    orders["dscf"] = dscf_order(aD, AL2)[:, :max(T_LIST)]
                if "nn2" in methods:
                    cand2, X2raw = build_candidates_and_features_v2(
                        aD, ga_info, C2, ND2, AL2)
                    X2 = (X2raw - mu2) / sd2
                    o2 = np.argsort(-ranker2.logits(X2), axis=1, kind="stable")
                    orders["nn2"] = np.take_along_axis(cand2, o2, axis=1)[:, :max(T_LIST)]
                llr_a, bits_a, wrong_a = llr[idxa], bits[idxa], wrong[idxa]
                for m, seq in orders.items():
                    pms = [pm0]
                    outs = [u0[idxa][:, info]]
                    for t in range(max(T_LIST)):
                        ut, dt = dec.decode(llr_a, flip_pos=info[seq[:, t]])
                        pms.append(sequence_path_metric(ut, dt))
                        outs.append(ut[:, info])
                    PM = np.stack(pms, axis=1)
                    for T in T_LIST:
                        sel = np.argmin(PM[:, :1 + T], axis=1)
                        out = outs[0].copy()
                        for j in range(1, 1 + T):
                            pick = sel == j
                            if pick.any():
                                out[pick] = outs[j][pick]
                        now_wrong = np.any(out != bits_a, axis=1)
                        st = stats[m][T]
                        st["rescue"] += int((wrong_a & ~now_wrong).sum())
                        st["harm"] += int((~wrong_a & now_wrong).sum())
                        st["err"] += int(now_wrong.sum())
                        st["bit_err"] += int(np.count_nonzero(out != bits_a))
                        pc = paired_counts(wrong_a, now_wrong)
                        st["n00"] += pc.n00; st["n01"] += pc.n01
                        st["n10"] += pc.n10; st["n11"] += pc.n11
            el = time.perf_counter() - t0
            fer_sc = sc_err / frames
            ber_sc = bit_err_sc / (frames * K)
            lo_sc, hi_sc = cp_ci(sc_err, frames)
            act_rate = act_n / frames
            floor = missed_err / frames
            gate_miss = missed_err / max(sc_err, 1)       # 1 − recall theo SNR
            lo_tr, hi_tr = TRAIN_POOL[N]
            for m in methods:
                for T in T_LIST:
                    st = stats[m][T]
                    fe = st["err"] + missed_err
                    bit_end = st["bit_err"] + inactive_bit_err
                    fer_end = fe / frames
                    ber_end = bit_end / (frames * K)
                    lo_e, hi_e = cp_ci(fe, frames)
                    pc = PairedBinaryCounts(
                        n00=st["n00"] + inactive_correct,
                        n01=st["n01"], n10=st["n10"],
                        n11=st["n11"] + inactive_wrong)
                    cost = (sc_ops * (1 + act_rate * T) + det.macs_per_frame()
                            + act_rate * extra[m]) / sc_ops
                    rows.append(dict(
                        N=N, K=K, snr=snr, method=m, T=T, frames=frames,
                        bits_per_frame=K,
                        bit_errors_sc=bit_err_sc, frame_errors_sc=sc_err,
                        ber_sc=ber_sc, bler_sc=fer_sc,
                        fer_sc=fer_sc, fer_sc_lo=lo_sc, fer_sc_hi=hi_sc,
                        bit_errors_end=bit_end, frame_errors_end=fe,
                        ber_end=ber_end, bler_end=fer_end,
                        fer_end=fer_end, fer_end_lo=lo_e, fer_end_hi=hi_e,
                        fe_end=fe, low_stat=int(fe < 100),
                        paired_sc_method_n00=pc.n00,
                        paired_sc_method_n01=pc.n01,
                        paired_sc_method_n10=pc.n10,
                        paired_sc_method_n11=pc.n11,
                        paired_sc_method_risk_diff=pc.risk_difference,
                        paired_sc_method_mcnemar_p=mcnemar_exact(pc),
                        activation_rate=act_rate, missed_floor=floor,
                        gate_miss_given_error=gate_miss,
                        rescue_per_frame=st["rescue"] / frames,
                        harm_per_frame=st["harm"] / frames,
                        cost_multiplier=cost, cost_proxy_multiplier=cost,
                        cost_scope="partial operation-count proxy",
                        in_train_range=int(lo_tr <= snr <= hi_tr),
                        gate=args.gate, eta_used=eta_pt,
                        elapsed_s_point=round(el, 3)))
            print(f"P({N},{K})@{snr} [{el:5.1f}s] SC {fer_sc:.3e} act {act_rate:.3f} "
                  f"floor {floor:.2e} | T=4: " +
                  "  ".join(f"{m} {(stats[m][4]['err'] + missed_err) / frames:.3e}"
                            for m in methods), flush=True)
            with open(OUT / f"{args.out}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            with open(OUT / f"{args.out}.meta.json", "w") as fh:
                json.dump(meta, fh, indent=1, ensure_ascii=False)
    print(f"# saved results/selective_v2/{args.out}.csv")


if __name__ == "__main__":
    main()

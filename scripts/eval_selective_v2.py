"""Vòng kín GĐ7 v2 — selective neural-assisted SC KHÔNG CRC, stream tươi.

Kiến trúc:  SC → failure detector (LR + Platt, η chọn trên val cho recall≥0.99)
            → nếu kích hoạt: thử T ứng viên flip theo thứ tự của từng phương
            pháp (min-|LLR| / DSCF α=0.3 / NN ranker v1b / NN ranker v2),
            MỖI ứng viên re-decode SC; TỰ KIỂM KHÔNG CRC: chọn quỹ đạo có
            path metric PM = Σ softplus(−(1−2u)λ) nhỏ nhất giữa
            {bản gốc} ∪ {T bản flip}.

Đo trên stream mô phỏng TƯƠI (seed 71001 — độc lập mọi dữ liệu huấn luyện).
Stream chỉ phụ thuộc (SEED, N, batch) ⇒ các lần chạy với --methods khác nhau
đo trên ĐÚNG các frame ấy (so sánh bit-exact giữa các CSV cùng seed/batch).

    python3 scripts/eval_selective_v2.py                              # 3 pp gốc
    python3 scripts/eval_selective_v2.py --methods nn2 --out selective_v2_nn2
    python3 scripts/eval_selective_v2.py --methods nn2 --only-N 1024 ...
"""
from __future__ import annotations

import argparse, csv, json, sys, time, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from polarlib import (CheckpointedSCDecoder, SCDecoder, awgn_llr,
                      construct_ga, ebn0_to_sigma, encode)
from polarlib.features import (build_candidates, build_features,
                               build_candidates_and_features_v2)
from polarlib.flip_metrics import minllr_order, dscf_order, sequence_path_metric
from polarlib.mlp import MLPRanker
from polarlib.stats import PairedBinaryCounts, mcnemar_exact, paired_counts
from src.neural.failure_detector import (LogisticDetector, fit_platt, _sigmoid)
from src.neural.quantize import QuantLR, QuantRanker
from src.utils.sc_error_dataset import load_split
from collect_sc_errors import build_features as det_features   # 12 đặc trưng detector

D = ROOT / "results" / "sc_error_dataset"
OUT = ROOT / "results" / "selective_v2"
CFGS = [(128, 64, 2.5, 100000), (1024, 512, 2.0, 150000)]
SNRS_POOL = {128: [2.0, 2.5, 3.0], 1024: [1.5, 2.0, 2.5]}
T_LIST = [1, 2, 4]
SEED = 71001


def prep_detector(N, K):
    """LR + Platt (fit val) + η recall≥0.99 (chọn trên val, thang Platt)."""
    det, meta = LogisticDetector.load(ROOT / "results" / "failure_detector" / f"lr_N{N}.npz")
    Xv, yv, wv = [], [], []
    for snr in SNRS_POOL[N]:
        ds = load_split(D, N, K, snr, "val")
        Xv.append(ds.features); yv.append(ds.frame_error.astype(float))
        wv.append(ds.sample_weight)
    Xv, yv, wv = map(np.concatenate, (Xv, yv, wv))
    z = det.logits(Xv)
    a, b = fit_platt(z, yv, wv)
    pv = _sigmoid(a * z + b)
    # η nhỏ nhất đạt recall ≥ 0.99 trên val
    etas = np.unique(np.round(pv, 6))
    best = None
    for eta in etas:
        act = pv > eta
        rec = wv[act & (yv == 1)].sum() / wv[yv == 1].sum()
        if rec >= 0.99:
            cand = (float(wv[act].sum() / wv.sum()), float(eta))
            if best is None or cand < best:
                best = cand
    eta = best[1]
    from src.neural.failure_detector import expected_calibration_error
    ece_platt, _ = expected_calibration_error(pv, yv, wv)
    return det, (a, b), eta, dict(platt_a=float(a), platt_b=float(b), eta=float(eta),
                                  val_activation=float(best[0]), val_ece_platt=float(ece_platt))


def flush(rows, meta_all, out):
    """Ghi tăng dần sau mỗi N (kỷ luật D10 — chịu được restart)."""
    with open(OUT / f"{out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(OUT / f"{out}.meta.json", "w") as fh:
        json.dump(meta_all, fh, indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="minllr,dscf,nn",
                    help="tập con của: minllr,dscf,nn,nn2")
    ap.add_argument("--out", default="selective_v2")
    ap.add_argument("--only-N", type=int, default=None, dest="only_n")
    ap.add_argument("--quant", choices=["none", "int8"], default="none",
                    help="int8: PTQ software emulation cho detector+ranker; "
                         "SC/features/requant vẫn chưa bit-true integer")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="giới hạn frame mỗi cấu hình cho smoke test; artifact "
                         "phải dùng --out riêng, không phải số liệu công bố")
    ap.add_argument("--retry-backend", choices=["full", "partial"],
                    default="full",
                    help="full=re-decode toàn cây; partial=khôi phục prefix từ trace")
    args = ap.parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    rows, meta_all = [], {}
    for N, K, snr, n_frames in CFGS:
        if args.only_n is not None and N != args.only_n:
            continue
        if args.max_frames is not None:
            if args.max_frames <= 0:
                raise ValueError("--max-frames phải dương")
            n_frames = min(n_frames, args.max_frames)
        rate = K / N
        info, frozen, ga_m = construct_ga(N, K, 2.0, rate)
        ga_info = ga_m[info]
        dec = SCDecoder(N, frozen)
        partial_dec = (CheckpointedSCDecoder(N, frozen)
                       if args.retry_backend == "partial" else None)
        det, (pa, pb), eta, dmeta = prep_detector(N, K)
        meta_all[f"N{N}"] = dict(**dmeta, snr=snr, frames=n_frames, seed=SEED,
                                 T_list=T_LIST, methods=methods,
                                 detector_macs=int(det.macs_per_frame()))
        if "nn" in methods:
            ranker, z = MLPRanker.load(ROOT / "results" / "models" / f"corrector_v1b_N{N}.npz")
            mu, sd, Cc = z["mu"], z["sd"], int(z["C"])
            meta_all[f"N{N}"].update(ranker_params=int(ranker.param_count()),
                                     ranker_macs=int(ranker.macs_per_frame(Cc)))
        if "nn2" in methods:
            ranker2, z2 = MLPRanker.load(ROOT / "results" / "models" / f"corrector_v2_N{N}.npz")
            mu2, sd2 = z2["mu"], z2["sd"]
            C2, ND2, AL2 = int(z2["C"]), int(z2["n_dscf"]), float(z2["alpha"])
            meta_all[f"N{N}"].update(
                ranker2_params=int(ranker2.param_count()),
                ranker2_macs=int(ranker2.macs_per_frame(C2)),
                ranker2_C=C2, ranker2_n_dscf=ND2, ranker2_alpha=AL2,
                ranker2_note="đặc trưng DSCF thêm K softplus/frame kích hoạt (LUT/PWL khi fixed-point)")
        qdet = qrk = None
        if args.quant == "int8":
            QD = ROOT / "results" / "quantization"
            qdet = QuantLR.load(QD / f"lr_int8_N{N}.npz")
            if "nn2" in methods:
                qrk = QuantRanker.load(QD / f"corrector_v2_int8_N{N}.npz")
            meta_all[f"N{N}"].update(quant="int8_software_emulation",
                                     quant_scope="learned blocks only; not full bit-true decoder",
                                     det_memory_bytes=qdet.memory_bytes(),
                                     ranker_memory_bytes=(qrk.memory_bytes() if qrk else None))
        rng = np.random.default_rng([SEED, N])
        sigma = ebn0_to_sigma(snr, rate)
        stats = {m: {T: dict(err=0, bit_err=0, rescue=0, harm=0, red=0,
                             n00=0, n01=0, n10=0, n11=0,
                             retry_node_ops=0, retry_full_node_ops=0,
                             retry_restore_bytes=0)
                     for T in T_LIST}
                 for m in methods}
        frames = sc_err = bit_err_sc = act_n = missed_err = 0
        inactive_bit_err = inactive_correct = inactive_wrong = 0
        trace_cache_bytes_peak = trace_cache_xor_ops = 0
        t0 = time.perf_counter()
        batch = 3000 if N == 128 else 1000
        meta_all[f"N{N}"].update(batch=batch, schema_version=2,
                                 retry_backend=args.retry_backend,
                                 paired_reference="SC vs method on identical frames")
        while frames < n_frames:
            B = min(batch, n_frames - frames)
            bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
            x = encode(bits, info, N)
            llr, _ = awgn_llr(x, sigma, rng)
            if partial_dec is None:
                trace = None
                u0, d0 = dec.decode(llr)
            else:
                trace = partial_dec.decode_with_trace(llr)
                u0, d0 = trace.base_u, trace.base_dec_llr
                trace_cache_bytes_peak = max(trace_cache_bytes_peak,
                                             trace.cache_bytes)
                trace_cache_xor_ops += trace.cache_xor_ops
            bit_wrong0 = u0[:, info] != bits
            wrong = np.any(bit_wrong0, axis=1)
            sc_err += int(wrong.sum())
            bit_err_sc += int(bit_wrong0.sum())
            a_dec = np.abs(d0[:, info])
            fx = det_features(a_dec, np.abs(llr))
            if qdet is not None:
                act = qdet.activate(fx)          # integer-only, ngưỡng gấp η+Platt
            else:
                act = _sigmoid(pa * det.logits(fx) + pb) > eta
            act_n += int(act.sum())
            missed_err += int((wrong & ~act).sum())
            inactive = ~act
            inactive_bit_err += int(bit_wrong0[inactive].sum())
            inactive_wrong += int(wrong[inactive].sum())
            inactive_correct += int(inactive.sum() - wrong[inactive].sum())
            idx = np.where(act)[0]
            if idx.size == 0:
                frames += B
                continue
            aD = a_dec[idx]
            pm0 = sequence_path_metric(u0[idx], d0[idx])
            orders = {}
            if "minllr" in methods:
                orders["minllr"] = minllr_order(aD)[:, :max(T_LIST)]
            if "dscf" in methods:
                orders["dscf"] = dscf_order(aD, 0.3)[:, :max(T_LIST)]
            if "nn" in methods:
                cand = build_candidates(aD, Cc)
                Xr = (build_features(aD, cand, ga_info) - mu) / sd
                nn_o = np.argsort(-ranker.logits(Xr), axis=1, kind="stable")
                orders["nn"] = np.take_along_axis(cand, nn_o, axis=1)[:, :max(T_LIST)]
            if "nn2" in methods:
                cand2, X2raw = build_candidates_and_features_v2(
                    aD, ga_info, C2, ND2, AL2)
                if qrk is not None:
                    sc2 = qrk.scores(X2raw).astype(np.float64)   # mu/sd đã fold
                else:
                    sc2 = ranker2.logits((X2raw - mu2) / sd2)
                o2 = np.argsort(-sc2, axis=1, kind="stable")
                orders["nn2"] = np.take_along_axis(cand2, o2, axis=1)[:, :max(T_LIST)]
            llr_a = llr[idx]
            bits_a = bits[idx]
            wrong_a = wrong[idx]
            for m, seq in orders.items():
                # PM các ứng viên (tối đa Tmax re-decode mỗi frame kích hoạt)
                pms = [pm0]
                outs = [u0[idx][:, info]]
                retry_cost = []
                for t in range(max(T_LIST)):
                    flip_active = info[seq[:, t]]
                    if partial_dec is None:
                        ut, dt = dec.decode(llr_a, flip_pos=flip_active)
                        retry_cost.append((idx.size * N * int(np.log2(N)), 0))
                    else:
                        flip_all = np.full(B, -1, dtype=np.int64)
                        flip_all[idx] = flip_active
                        ut_all, dt_all, rst = partial_dec.recover(trace, flip_all)
                        ut, dt = ut_all[idx], dt_all[idx]
                        retry_cost.append((rst.node_ops, rst.restored_bytes))
                    pms.append(sequence_path_metric(ut, dt))
                    outs.append(ut[:, info])
                PM = np.stack(pms, axis=1)          # (A, 1+Tmax)
                for T in T_LIST:
                    sel = np.argmin(PM[:, :1 + T], axis=1)   # 0 = giữ bản gốc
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
                    st["red"] += idx.size * T
                    st["retry_node_ops"] += sum(x[0] for x in retry_cost[:T])
                    st["retry_full_node_ops"] += idx.size * T * N * int(np.log2(N))
                    st["retry_restore_bytes"] += sum(x[1] for x in retry_cost[:T])
                    pc = paired_counts(wrong_a, now_wrong)
                    st["n00"] += pc.n00; st["n01"] += pc.n01
                    st["n10"] += pc.n10; st["n11"] += pc.n11
            frames += B
        el = time.perf_counter() - t0
        fer_sc = sc_err / frames
        ber_sc = bit_err_sc / (frames * K)
        act_rate = act_n / frames
        floor = missed_err / frames
        for m in methods:
            for T in T_LIST:
                st = stats[m][T]
                fe_end = st["err"] + missed_err
                bit_end = st["bit_err"] + inactive_bit_err
                fer_end = fe_end / frames
                ber_end = bit_end / (frames * K)
                pc = PairedBinaryCounts(
                    n00=st["n00"] + inactive_correct,
                    n01=st["n01"], n10=st["n10"],
                    n11=st["n11"] + inactive_wrong)
                if m == "nn":
                    macs_am = act_rate * ranker.macs_per_frame(Cc)
                elif m == "nn2":
                    macs_am = act_rate * ranker2.macs_per_frame(C2)
                else:
                    macs_am = 0.0
                rows.append(dict(
                    N=N, K=K, snr=snr, method=m, T=T,
                    frames=frames, bits_per_frame=K,
                    bit_errors_sc=bit_err_sc, frame_errors_sc=sc_err,
                    ber_sc=ber_sc, bler_sc=fer_sc, fer_sc=fer_sc,
                    bit_errors_end=bit_end, frame_errors_end=fe_end,
                    ber_end=ber_end, bler_end=fer_end, fer_end=fer_end,
                    paired_sc_method_n00=pc.n00,
                    paired_sc_method_n01=pc.n01,
                    paired_sc_method_n10=pc.n10,
                    paired_sc_method_n11=pc.n11,
                    paired_sc_method_risk_diff=pc.risk_difference,
                    paired_sc_method_mcnemar_p=mcnemar_exact(pc),
                    activation_rate=act_rate, missed_floor=floor,
                    rescue_per_frame=st["rescue"] / frames,
                    harm_per_frame=st["harm"] / frames,
                    redecodes_per_frame=st["red"] / frames,
                    det_macs_per_frame=det.macs_per_frame(),
                    ranker_macs_amortized=macs_am))
                rows[-1].update(
                    retry_backend=args.retry_backend,
                    retry_node_ops_per_frame=st["retry_node_ops"] / frames,
                    retry_restore_bytes_per_frame=st["retry_restore_bytes"] / frames,
                    retry_saved_vs_full_fraction=(
                        0.0 if st["retry_full_node_ops"] == 0 else
                        (st["retry_full_node_ops"] - st["retry_node_ops"])
                        / st["retry_full_node_ops"]),
                )
                print(f"P({N},{K})@{snr} {m:>6} T={T}: FER {fer_sc:.3e}→{fer_end:.3e} "
                      f"(floor {floor:.2e}, rescue {st['rescue']}, harm {st['harm']})",
                      flush=True)
        meta_all[f"N{N}"]["elapsed_s"] = round(el, 1)
        meta_all[f"N{N}"].update(
            trace_cache_bytes_peak=trace_cache_bytes_peak,
            trace_cache_xor_ops_total=trace_cache_xor_ops,
            trace_scope="software full-tree beta cache; not RTL memory architecture")
        flush(rows, meta_all, args.out)
    print(f"# saved results/selective_v2/{args.out}.csv")


if __name__ == "__main__":
    main()

"""GĐ8 v1 — PTQ INT8/6/4 cho detector LR + ranker v2, đánh giá offline trên val.

Calibration: TRAIN split (percentile 99.9). Đánh giá offline: VAL split
(detector: agreement/recall/activation so với đường float; ranker: coverage
trên mọi frame lỗi). Xuất artifact INT8 + bảng sweep bit-width.
Vòng kín stream 71001 với INT8: `eval_selective_v2.py --quant int8`.

    python3 scripts/quantize_models.py
"""
from __future__ import annotations

import json, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from polarlib import construct_ga
from polarlib.features import build_candidates_and_features_v2, label_in_candidates
from polarlib.mlp import MLPRanker
from src.neural.failure_detector import LogisticDetector, _sigmoid
from src.neural.quantize import QuantLR, QuantRanker
from src.utils.sc_error_dataset import load_split
from eval_selective_v2 import prep_detector
from train_corrector_v2 import load_error_frames, rank_of_truth_from_order, coverage

D = ROOT / "results" / "sc_error_dataset"
OUT = ROOT / "results" / "quantization"
CFGS = [(128, 64, [2.0, 2.5, 3.0]), (1024, 512, [1.5, 2.0, 2.5])]
BITS = (8, 6, 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for N, K, snrs in CFGS:
        info, _, ga_m = construct_ga(N, K, 2.0, K / N)
        ga_info = ga_m[info]
        det, (pa, pb), eta, _ = prep_detector(N, K)
        ranker, z2 = MLPRanker.load(ROOT / "results" / "models" / f"corrector_v2_N{N}.npz")
        mu, sd = z2["mu"], z2["sd"]
        C2, ND2, AL2 = int(z2["C"]), int(z2["n_dscf"]), float(z2["alpha"])

        # ---------------- calibration (TRAIN) ----------------
        Xdet_cal = np.concatenate([load_split(D, N, K, s, "train").features for s in snrs])
        Atr, ftr, _ = load_error_frames(N, K, snrs, "train")
        cand_tr, Xrk_tr = build_candidates_and_features_v2(
            Atr, ga_info, C2, ND2, AL2)
        Xrk_cal = Xrk_tr.reshape(-1, 10)

        # ---------------- đánh giá offline (VAL) ----------------
        Xv, yv, wv = [], [], []
        for s in snrs:
            ds = load_split(D, N, K, s, "val")
            Xv.append(ds.features); yv.append(ds.frame_error.astype(float))
            wv.append(ds.sample_weight)
        Xv, yv, wv = map(np.concatenate, (Xv, yv, wv))
        act_f = _sigmoid(pa * det.logits(Xv) + pb) > eta
        rec_f = wv[act_f & (yv == 1)].sum() / wv[yv == 1].sum()
        act_rate_f = wv[act_f].sum() / wv.sum()

        Ava, feva, _ = load_error_frames(N, K, snrs, "val")
        cand_v, Xrv = build_candidates_and_features_v2(
            Ava, ga_info, C2, ND2, AL2)
        y2v = label_in_candidates(cand_v, feva)
        o_f = np.argsort(-ranker.logits((Xrv - mu) / sd), axis=1, kind="stable")
        cov_f = {f"top{T}": coverage(rank_of_truth_from_order(o_f, y2v), T)
                 for T in (1, 2, 4, 8)}

        rows = {"float": dict(det_recall=float(rec_f), det_activation=float(act_rate_f),
                              det_agree=1.0, ranker_top1_agree=1.0, coverage=cov_f)}
        for bits in BITS:
            qd = QuantLR.build(det, pa, pb, eta, Xdet_cal, bits)
            qr = QuantRanker.build(ranker, mu, sd, Xrk_cal, bits)
            act_q = qd.activate(Xv)
            rec_q = wv[act_q & (yv == 1)].sum() / wv[yv == 1].sum()
            o_q = np.argsort(-qr.scores(Xrv).astype(np.float64), axis=1, kind="stable")
            cov_q = {f"top{T}": coverage(rank_of_truth_from_order(o_q, y2v), T)
                     for T in (1, 2, 4, 8)}
            rows[f"int{bits}"] = dict(
                det_recall=float(rec_q),
                det_activation=float(wv[act_q].sum() / wv.sum()),
                det_agree=float(np.mean(act_q == act_f)),
                ranker_top1_agree=float(np.mean(o_q[:, 0] == o_f[:, 0])),
                coverage=cov_q,
                det_memory_bytes=qd.memory_bytes(),
                ranker_memory_bytes=qr.memory_bytes())
            if bits == 8:                                   # artifact deployment
                qd.save(OUT / f"lr_int8_N{N}.npz")
                qr.save(OUT / f"corrector_v2_int8_N{N}.npz")
        ranker_mem_f = int(ranker.memory_bytes(32) + (mu.size + sd.size) * 4)
        det_mem_f = int((det.W.size + 1 + 2 + det.mu.size + det.sd.size) * 4)
        report[f"N{N}"] = dict(rows=rows, eta=float(eta), platt=(float(pa), float(pb)),
                               float_memory_bytes=dict(det=det_mem_f, ranker=ranker_mem_f),
                               calib="train, percentile 99.9",
                               val_error_frames=int(len(feva)))
        print(f"P({N},{K}):")
        for name, r in rows.items():
            print(f"  {name:>6}: cov@1/@4 {r['coverage']['top1']:.3f}/{r['coverage']['top4']:.3f}"
                  f"  det_recall {r['det_recall']:.4f}  act {r['det_activation']:.3f}"
                  f"  agree(det/rank) {r['det_agree']:.4f}/{r['ranker_top1_agree']:.3f}")
    with open(OUT / "quant_report.json", "w") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print("# saved results/quantization/ (lr_int8_N*.npz, corrector_v2_int8_N*.npz, quant_report.json)")


if __name__ == "__main__":
    main()

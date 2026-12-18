"""Corrector v2 (C12) — vá trần cấu trúc của v1b theo đường cải tiến ghi ở C11.

Ba thay đổi so với v1b, mỗi thay đổi nhắm một nguyên nhân đã chẩn đoán:
  1. ỨNG VIÊN HỢP NHẤT C=32 = top-24 |Λ| ∪ top-8 DSCF (bù đủ, sắp theo |Λ|):
     v1b bị trần C=16 min-|Λ| — DSCF được xếp hạng TOÀN CỤC K vị trí nên với
     tới các vị trí ngoài top-16; nay top-8 DSCF ⊆ ứng viên ⇒ với T ≤ 8, NN
     chỉ có thể thua DSCF vì XẾP HẠNG, không vì không với tới.
  2. ĐẶC TRƯNG DSCF (10 = 8 cũ + log1p(M_DSCF) + hạng DSCF/K): ranker nhận
     prior giải tích mạnh nhất làm đầu vào và học phần dư quanh nó.
  3. HUẤN LUYỆN TRÊN PHÂN BỐ KÍCH HOẠT: chỉ frame lỗi QUA CỔNG detector
     LR+Platt (η chọn trên val cho recall ≥ 0.99) — khớp phân bố deployment.

Đánh giá val trên CÙNG MẪU SỐ mọi frame lỗi (so được với bảng v1b);
kết luận cuối cùng thuộc vòng kín stream tươi (eval_selective_v2.py --methods nn2).

    python3 scripts/train_corrector_v2.py
"""
from __future__ import annotations

import json, sys, pathlib, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT))

import numpy as np

from polarlib import construct_ga
from polarlib.features import (build_candidates, build_features,
                               build_candidates_and_features_v2,
                               label_in_candidates)
from polarlib.flip_metrics import minllr_order, dscf_order
from polarlib.mlp import MLPRanker, gradcheck
from src.neural.failure_detector import LogisticDetector, fit_platt, _sigmoid
from src.utils.sc_error_dataset import load_split

D = ROOT / "results" / "sc_error_dataset"
OUT = ROOT / "results" / "models"
C1, C2, NDSCF, ALPHA = 16, 32, 8, 0.3
CFGS = [(128, 64, [2.0, 2.5, 3.0]), (1024, 512, [1.5, 2.0, 2.5])]


def prep_gate(N, K, snrs):
    """Cổng deployment y hệt eval_selective_v2: LR + Platt(val) + η(recall≥0.99)."""
    det, _ = LogisticDetector.load(ROOT / "results" / "failure_detector" / f"lr_N{N}.npz")
    Xv, yv, wv = [], [], []
    for snr in snrs:
        ds = load_split(D, N, K, snr, "val")
        Xv.append(ds.features); yv.append(ds.frame_error.astype(float))
        wv.append(ds.sample_weight)
    Xv, yv, wv = map(np.concatenate, (Xv, yv, wv))
    z = det.logits(Xv)
    a, b = fit_platt(z, yv, wv)
    pv = _sigmoid(a * z + b)
    best = None
    for eta in np.unique(np.round(pv, 6)):
        act = pv > eta
        rec = wv[act & (yv == 1)].sum() / wv[yv == 1].sum()
        if rec >= 0.99:
            cand = (float(wv[act].sum() / wv.sum()), float(eta))
            if best is None or cand < best:
                best = cand
    return det, float(a), float(b), best[1]


def load_error_frames(N, K, snrs, split):
    """(a_dec (F,K) thứ tự giải mã, first_err (F,), feat_detector (F,12))."""
    As, Fs, Xd = [], [], []
    for snr in snrs:
        ds = load_split(D, N, K, snr, split)
        m = ds.frame_error == 1
        As.append(ds.dec_llr_abs_info[m])
        Fs.append(np.argmax(ds.error_vector[m], axis=1))
        Xd.append(ds.features[m])
    return np.concatenate(As), np.concatenate(Fs), np.concatenate(Xd)


def rank_of_truth_from_order(order, y):
    F = order.shape[0]
    out = np.full(F, -1, dtype=np.int64)
    for f in range(F):
        if y[f] >= 0:
            out[f] = int(np.where(order[f] == y[f])[0][0])
    return out


def coverage(order_rank, T):
    return float(((order_rank >= 0) & (order_rank < T)).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gc = gradcheck()
    assert gc < 1e-4
    print(f"# gradcheck OK ({gc:.2e})")
    for N, K, snrs in CFGS:
        info, _, ga_m = construct_ga(N, K, 2.0, K / N)
        ga_info = ga_m[info]
        det, pa, pb, eta = prep_gate(N, K, snrs)
        print(f"# gate N={N}: platt=({pa:.4f},{pb:.4f}) eta={eta:.6f}")

        # -------- train: frame lỗi ĐÃ QUA CỔNG (phân bố deployment) --------
        Atr, ftr, Xd = load_error_frames(N, K, snrs, "train")
        p = _sigmoid(pa * det.logits(Xd) + pb)
        keep = p > eta
        n_all, n_keep = len(keep), int(keep.sum())
        Atr, ftr = Atr[keep], ftr[keep]
        cand_tr, Xtr = build_candidates_and_features_v2(
            Atr, ga_info, C2, NDSCF, ALPHA)
        ytr = label_in_candidates(cand_tr, ftr).astype(np.int64)
        mtr = ytr >= 0
        mu = Xtr[mtr].reshape(-1, Xtr.shape[2]).mean(0)
        sd = Xtr[mtr].reshape(-1, Xtr.shape[2]).std(0) + 1e-8
        model = MLPRanker(Xtr.shape[2], 24, seed=42)
        model.init_adam()
        rng = np.random.default_rng(42)
        Xl, yl = Xtr[mtr], ytr[mtr]
        t0 = time.perf_counter()
        for ep in range(60):
            p2 = rng.permutation(len(yl))
            for k in range(0, len(p2), 512):
                sl = p2[k:k + 512]
                _, grads, _ = model.loss_grad((Xl[sl] - mu) / sd, yl[sl])
                model.adam_step(grads, lr=1e-3)
        tt = time.perf_counter() - t0

        # -------- val: CÙNG MẪU SỐ mọi frame lỗi (so được với bảng v1b) ----
        Ava, feva, _ = load_error_frames(N, K, snrs, "val")
        rt_ml = rank_of_truth_from_order(minllr_order(Ava), feva)
        rt_ds = rank_of_truth_from_order(dscf_order(Ava, ALPHA), feva)
        # v1b (C=16 min-|Λ|)
        m1, z1 = MLPRanker.load(OUT / f"corrector_v1b_N{N}.npz")
        cand1 = build_candidates(Ava, int(z1["C"]))
        y1 = label_in_candidates(cand1, feva)
        o1 = np.argsort(-m1.logits((build_features(Ava, cand1, ga_info)
                                    - z1["mu"]) / z1["sd"]), axis=1, kind="stable")
        rt_v1 = rank_of_truth_from_order(o1, y1)
        # v2 (C=32 hợp nhất)
        cand2, Xva2 = build_candidates_and_features_v2(
            Ava, ga_info, C2, NDSCF, ALPHA)
        y2 = label_in_candidates(cand2, feva)
        o2 = np.argsort(-model.logits((Xva2 - mu) / sd),
                        axis=1, kind="stable")
        rt_v2 = rank_of_truth_from_order(o2, y2)
        cov = {m: {f"top{T}": coverage(r, T) for T in (1, 2, 4, 8)}
               for m, r in (("minllr", rt_ml), ("dscf", rt_ds),
                            ("nn_v1b", rt_v1), ("nn_v2", rt_v2))}
        ceil16, ceil32 = float((y1 >= 0).mean()), float((y2 >= 0).mean())

        meta = dict(N=N, K=K, C=C2, n_dscf=NDSCF, alpha=ALPHA,
                    arch="plain-SC (no CRC), candidates = top-(C-8)|L| U top-8 DSCF",
                    features="8 v1 + log1p(M_DSCF) + rank_DSCF/K (10)",
                    train_error_frames_total=n_all,
                    train_after_gate=n_keep,
                    gate=dict(platt_a=pa, platt_b=pb, eta=eta),
                    params=int(model.param_count()),
                    macs_per_inference=int(model.macs_per_frame(C2)),
                    candidate_ceiling_val=dict(c16=ceil16, c32_union=ceil32),
                    coverage_val_all_error_frames=cov,
                    gradcheck=float(gc), train_time_s=round(tt, 1),
                    trained_on="error frames passing deployment gate (recall>=0.99)")
        model.save(OUT / f"corrector_v2_N{N}.npz",
                   extra={"mu": mu, "sd": sd, "C": np.int64(C2),
                          "n_dscf": np.int64(NDSCF), "alpha": np.float64(ALPHA)})
        with open(OUT / f"corrector_v2_N{N}.meta.json", "w") as fh:
            json.dump(meta, fh, indent=1, ensure_ascii=False)
        print(f"P({N},{K}) train {n_keep}/{n_all} qua cổng | trần cand 16→32∪: "
              f"{ceil16:.3f}→{ceil32:.3f}")
        for m in ("minllr", "dscf", "nn_v1b", "nn_v2"):
            c = cov[m]
            print(f"   {m:>7}: @1 {c['top1']:.3f}  @2 {c['top2']:.3f}  "
                  f"@4 {c['top4']:.3f}  @8 {c['top8']:.3f}")
    print("# saved corrector_v2_N{128,1024}.npz (+meta)")


if __name__ == "__main__":
    main()

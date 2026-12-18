"""Huấn luyện failure detector (GĐ6) — fit trên TRAIN, hiệu chỉnh + chọn η trên VAL.

    python3 scripts/train_failure_detector.py
TEST không được mở ở đây (kỷ luật một-lần-mở nằm ở evaluate_failure_detector.py).
"""
from __future__ import annotations

import json, sys, time, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT))

import numpy as np

from src.utils.sc_error_dataset import load_split
from src.neural.failure_detector import (LogisticDetector, MLPDetector,
                                         fit_temperature, weighted_metrics,
                                         weighted_roc, gradcheck_mlp)

D = ROOT / "results" / "sc_error_dataset"
OUT = ROOT / "results" / "failure_detector"
CFGS = [(128, 64, [2.0, 2.5, 3.0]), (1024, 512, [1.5, 2.0, 2.5])]


def pooled(N, K, snrs, split):
    X, y, w = [], [], []
    for snr in snrs:
        ds = load_split(D, N, K, snr, split)
        X.append(ds.features)
        y.append(ds.frame_error.astype(float))
        w.append(ds.sample_weight)
    return np.concatenate(X), np.concatenate(y), np.concatenate(w)


def pick_operating_points(p, y, w):
    """Chọn η trên VAL: (a) recall ≥ 0.99 với activation nhỏ nhất;
    (b) activation ≤ 2×FER với recall lớn nhất."""
    fer = float(np.sum(w * y) / np.sum(w))
    etas = np.unique(np.round(p, 6))
    best_a = dict(eta=0.0, activation_rate=1.0)         # recall-first
    best_b = None                                        # budget 2xFER
    for eta in etas:
        m = weighted_metrics(p, y, w, eta)
        if m["recall"] >= 0.99 and m["activation_rate"] < best_a["activation_rate"]:
            best_a = m
        if m["activation_rate"] <= 2 * fer and (best_b is None or m["recall"] > best_b["recall"]):
            best_b = m
    return fer, best_a, best_b


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gc = gradcheck_mlp()
    # dung sai 1e-4: sai phân hữu hạn qua softplus/sigmoid tích lũy roundoff
    # float64 cỡ 1e-6..1e-5; gradient giải tích đúng nếu dưới ngưỡng này.
    assert gc < 1e-4, f"gradcheck FAIL {gc}"
    print(f"# gradcheck MLP OK ({gc:.2e})")
    all_metrics = {"gradcheck_mlp": gc}
    for N, K, snrs in CFGS:
        Xtr, ytr, wtr = pooled(N, K, snrs, "train")
        Xva, yva, wva = pooled(N, K, snrs, "val")
        pos_w = float(np.sum(wtr[ytr == 0]) / np.sum(wtr[ytr == 1]))
        print(f"== P({N},{K}): train {len(ytr)} frame (pos_weight={pos_w:.1f})")
        for name, model, hp in [
            ("lr", LogisticDetector(Xtr.shape[1], seed=42),
             dict(epochs=300, lr=0.05, batch=8192)),
            ("mlp", MLPDetector(Xtr.shape[1], hidden=8, seed=42),
             dict(epochs=200, lr=5e-3, batch=4096)),
        ]:
            t0 = time.perf_counter()
            model.fit(Xtr, ytr, wtr, pos_w, seed=42, **hp)
            # hiệu chỉnh trên val
            zv = model.logits(Xva)
            model.T = fit_temperature(zv, yva, wva)
            pv = model.predict_proba(Xva)
            _, _, auc = weighted_roc(pv, yva, wva)
            fer, op_a, op_b = pick_operating_points(pv, yva, wva)
            meta = dict(N=N, K=K, model=name, snrs=snrs, pos_weight=pos_w,
                        temperature=model.T, val_auc=auc, val_fer=fer,
                        eta_recall_first=op_a["eta"], val_op_recall_first=op_a,
                        eta_budget_2xfer=(op_b or {}).get("eta"),
                        val_op_budget_2xfer=op_b,
                        params=model.param_count(),
                        macs_per_frame=model.macs_per_frame(),
                        feature_names=list(load_split(D, N, K, snrs[0], "val").feature_names),
                        train_time_s=round(time.perf_counter() - t0, 1))
            if name == "lr":
                meta["coefficients_standardized"] = model.coefficients()
            model.save(OUT / f"{name}_N{N}.npz", extra=meta)
            all_metrics[f"{name}_N{N}"] = meta
            print(f"   {name}: val AUC={auc:.4f}  T={model.T:.2f}  "
                  f"η_recall99={op_a['eta']:.4f} (act={op_a['activation_rate']:.3f})  "
                  f"η_2xFER={(op_b or {}).get('eta')}")
    with open(OUT / "metrics_val.json", "w") as fh:
        json.dump(all_metrics, fh, indent=1, ensure_ascii=False)
    print("# saved models + metrics_val.json (TEST chưa mở)")


if __name__ == "__main__":
    main()

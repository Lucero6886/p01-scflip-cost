"""Huấn luyện cổng + bộ xếp hạng cho MỘT cấu hình (N, K) bổ sung, và chỉnh α của DSCF trên tập kiểm định
(EXP-021, 28/11/2026). Quy trình sao lại đúng quy trình của (1024, 512):

- tập đóng băng: GA thiết kế tại Eb/N0 mà SC có FER gần 0,07 nhất trên lưới 0,5 dB (ở (1024, 512) điểm
  thiết kế 2,0 dB có FER 0,073); ba SNR huấn luyện = điểm đó và hai điểm ±0,5 dB;
- số khung: huấn luyện 8400 / 17500 / 35000, kiểm định 1800 / 3750 / 7500 (như cấu hình gốc);
- cổng: hồi quy logistic 12 thống kê, entropy chéo có trọng số lớp, Adam 300 vòng; Platt trên kiểm định;
  η = ngưỡng có tỉ lệ kích hoạt nhỏ nhất còn giữ ≥ 99 % khung lỗi kiểm định;
- α chỉnh: giá trị trong lưới cho độ phủ lỗi-đầu trung bình @1,2,4,8 lớn nhất trên khung lỗi kiểm định
  đã qua cổng;
- bộ xếp hạng 10→24→1: nhãn = bit lỗi đầu tiên, softmax trên 32 ứng viên, Adam 60 vòng. Huấn luyện HAI bản:
  `ranker.npz` (đặc trưng DSCF với α = 0,3 — như bài) và `ranker_alpha.npz` (với α đã chỉnh).

Chế độ `--frozen-data` (chỉ cho (1024, 512) và (128, 64)): dùng dữ liệu và cổng ĐÓNG BĂNG, chỉ chỉnh α và
huấn luyện thêm `ranker_alpha.npz`; không ghi đè mô hình đóng băng nào.

    python3 scripts/extra_config_train.py --N 512 --K 256
    python3 scripts/extra_config_train.py --N 1024 --K 512 --frozen-data
Kết quả: results/regime_study/models/N<N>_K<K>/ (gate.npz, gate.json, ranker.npz, ranker_alpha.npz, alpha.json)
"""
from __future__ import annotations
import argparse, json, sys, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder
from polarlib.features import build_candidates_and_features_v2, label_in_candidates
from polarlib.mlp import MLPRanker
from src.neural.failure_detector import LogisticDetector, fit_platt, _sigmoid
from collect_sc_errors import build_features as det_features
from regime_study import MODELS, pick_alpha, load_config, tune_alpha_frozen

TRAIN_FR, VAL_FR = (8400, 17500, 35000), (1800, 3750, 7500)


def simulate(N, K, design, snr, frames, seed):
    info, frozen, _ = construct_ga(N, K, design, K / N)
    dec = SCDecoder(N, frozen); rng = np.random.default_rng(seed); sigma = ebn0_to_sigma(snr, K / N)
    X, y, A, F = [], [], [], []
    done = 0
    while done < frames:
        B = min(2000, frames - done)
        bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), sigma, rng)
        u, d = dec.decode(llr)
        e = u[:, info] != bits; w = e.any(axis=1); a = np.abs(d[:, info])
        X.append(det_features(a, np.abs(llr))); y.append(w)
        A.append(a[w].astype(np.float32)); F.append(np.argmax(e[w], axis=1)); done += B
    return np.concatenate(X), np.concatenate(y), np.concatenate(A), np.concatenate(F)


def train_ranker(A, F, ga_info, alpha):
    cand, X = build_candidates_and_features_v2(A, ga_info, 32, 8, alpha)
    yl = label_in_candidates(cand, F).astype(np.int64); m = yl >= 0
    mu = X[m].reshape(-1, X.shape[2]).mean(0); sd = X[m].reshape(-1, X.shape[2]).std(0) + 1e-8
    model = MLPRanker(X.shape[2], 24, seed=42); model.init_adam(); rng = np.random.default_rng(42)
    Xl, yy = X[m], yl[m]
    for ep in range(60):
        p = rng.permutation(len(yy))
        for k in range(0, len(p), 512):
            sl = p[k:k + 512]
            _, grads, _ = model.loss_grad((Xl[sl] - mu) / sd, yy[sl]); model.adam_step(grads, lr=1e-3)
    return model, mu, sd, int(m.sum()), float(m.mean())


def save_ranker(path, model, mu, sd, alpha):
    model.save(path, extra={"mu": mu, "sd": sd, "C": np.int64(32), "n_dscf": np.int64(8), "alpha": np.float64(alpha)})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--N", type=int, required=True); ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--frozen-data", action="store_true", dest="frozen_data")
    ap.add_argument("--dataset-root", default=None, dest="dataset_root", help="thư mục chứa tệp train (mặc định results/sc_error_dataset)")
    args = ap.parse_args()
    N, K = args.N, args.K; out = MODELS / f"N{N}_K{K}"; out.mkdir(parents=True, exist_ok=True); t0 = time.perf_counter()
    if args.frozen_data:
        from src.utils.sc_error_dataset import load_split
        cfg = load_config(N, K); alpha_t, tab = tune_alpha_frozen(N, K, cfg)
        info, _, ga_m = construct_ga(N, K, 2.0, K / N)
        D = pathlib.Path(args.dataset_root) if args.dataset_root else ROOT / "results" / "sc_error_dataset"
        snrs = {128: [2.0, 2.5, 3.0], 1024: [1.5, 2.0, 2.5]}[N]
        A, F, X = [], [], []
        for s in snrs:
            ds = load_split(D, N, K, s, "train"); m = ds.frame_error == 1
            A.append(ds.dec_llr_abs_info[m].astype(np.float32)); F.append(np.argmax(ds.error_vector[m], axis=1)); X.append(ds.features[m])
        A, F, X = np.concatenate(A), np.concatenate(F), np.concatenate(X)
        keep = _sigmoid(cfg["pa"] * cfg["det"].logits(X) + cfg["pb"]) > cfg["eta"]
        model, mu, sd, n_used, cov = train_ranker(A[keep], F[keep], ga_m[info], alpha_t)
        save_ranker(out / "ranker_alpha.npz", model, mu, sd, alpha_t)
        (out / "alpha.json").write_text(json.dumps(dict(alpha_tuned=alpha_t, alpha_validation_table={str(k): v for k, v in tab.items()},
                                                        ranker_alpha_train_frames=n_used, pool_coverage_train=cov,
                                                        note="frozen data and frozen gate; only alpha tuned and a second ranker trained"), indent=1), encoding="utf-8")
        print(f"N{N} K{K} frozen-data: alpha_t={alpha_t} table={tab} ranker_alpha on {n_used} frames [{time.perf_counter() - t0:.0f}s]"); return
    # ---- cấu hình mới: dò điểm thiết kế
    pilot = {}
    for i, s in enumerate(np.arange(0.5, 6.01, 0.5)):
        _, y, _, _ = simulate(N, K, float(s), float(s), 4000, [61001, N, K, i]); pilot[float(s)] = float(y.mean())
        if y.mean() < 0.003:
            break
    design = min(pilot, key=lambda s: abs(np.log(max(pilot[s], 1e-6)) - np.log(0.07)))
    snrs = [design - 0.5, design, design + 0.5]
    info, _, ga_m = construct_ga(N, K, design, K / N); ga_info = ga_m[info]
    tr = [simulate(N, K, design, s, f, [51001, N, K, i]) for i, (s, f) in enumerate(zip(snrs, TRAIN_FR))]
    va = [simulate(N, K, design, s, f, [51002, N, K, i]) for i, (s, f) in enumerate(zip(snrs, VAL_FR))]
    Xtr = np.concatenate([t[0] for t in tr]); ytr = np.concatenate([t[1] for t in tr]).astype(float)
    Xva = np.concatenate([t[0] for t in va]); yva = np.concatenate([t[1] for t in va]).astype(float)
    det = LogisticDetector(Xtr.shape[1], seed=42)
    det.fit(Xtr, ytr, np.ones_like(ytr), float((ytr == 0).sum() / max((ytr == 1).sum(), 1)), seed=42)
    zv = det.logits(Xva); pa, pb = fit_platt(zv, yva, np.ones_like(yva)); pv = _sigmoid(pa * zv + pb)
    best = None
    for eta in np.unique(np.round(pv, 6)):
        act = pv > eta; rec = (act & (yva == 1)).sum() / (yva == 1).sum()
        if rec >= 0.99:
            c = (float(act.mean()), float(eta)); best = c if best is None or c < best else best
    eta = best[1]
    det.save(out / "gate.npz", extra=dict(N=N, K=K))
    gate_pass = lambda X: _sigmoid(pa * det.logits(X) + pb) > eta
    # khung lỗi đã qua cổng (đặc trưng của khung lỗi lấy lại từ Xtr theo nhãn)
    Atr = np.concatenate([t[2] for t in tr]); Ftr = np.concatenate([t[3] for t in tr]); ktr = gate_pass(Xtr[ytr == 1])
    Ava = np.concatenate([t[2] for t in va]); Fva = np.concatenate([t[3] for t in va]); kva = gate_pass(Xva[yva == 1])
    alpha_t, tab = pick_alpha(Ava[kva], Fva[kva])
    m1, mu1, sd1, n1, cov1 = train_ranker(Atr[ktr], Ftr[ktr], ga_info, 0.3); save_ranker(out / "ranker.npz", m1, mu1, sd1, 0.3)
    m2, mu2, sd2, n2, cov2 = train_ranker(Atr[ktr], Ftr[ktr], ga_info, alpha_t); save_ranker(out / "ranker_alpha.npz", m2, mu2, sd2, alpha_t)
    g = dict(N=N, K=K, design_ebn0_db=design, pilot_sc_fer=pilot, train_snrs=snrs, train_frames=list(TRAIN_FR), val_frames=list(VAL_FR),
             train_error_frames=[int(t[1].sum()) for t in tr], platt_a=float(pa), platt_b=float(pb), eta=float(eta),
             val_activation=best[0], alpha_tuned=alpha_t, alpha_validation_table={str(k): v for k, v in tab.items()},
             ranker_train_frames=n1, pool_coverage_train=cov1,
             test_grid=[[design - 0.5, 30000], [design, 100000], [design + 0.5, 150000], [design + 1.0, 300000]],
             seeds=dict(pilot=61001, train=51001, val=51002, test=91001))
    (out / "gate.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    print(f"N{N} K{K}: design {design} pilot {pilot} eta {eta:.5f} act_val {best[0]:.3f} alpha_t {alpha_t} errs {g['train_error_frames']} [{time.perf_counter() - t0:.0f}s]")


if __name__ == "__main__":
    main()

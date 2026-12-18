"""EXP-024 (01/12/2026): các phép kiểm mà nhận xét của người hướng dẫn về bản thảo P01 v7.3 đòi hỏi.
Đề cương viết trước khi chạy: results/review_checks/PROTOCOL_EXP024_20261201.md (mọi tệp kết quả ghi SHA-256 của nó).

    P1  ba lần huấn luyện độc lập cổng + bộ xếp hạng cho (1024, 512)            train --rep 1|2|3
    P2  độ phủ của tập 32 ứng viên (nhãn khi bit lỗi đầu nằm ngoài tập)          train --rep 0 (kiểm dữ liệu đóng băng) + analyse
    P3  hoà path metric; sáu loại lỗi loại trừ nhau và phủ hết                    analyse
    P4  cổng nhẹ: ngưỡng trên độ lớn LLR lá nhỏ nhất                              run + analyse
    P5  phép đếm trọng số đơn vị (cost_unit_weight.py) và so cùng ngân sách kỳ vọng với số đếm mới   analyse
(P6, đối chiếu SCL, ở scl_xcheck.py.)

Mã (1024, 512), GA 2,0 dB, không CRC; luồng thử [91001, 1024, idx] — ĐÚNG các khung của Bảng I (EXP-021).

Cách chạy khác regime_study.py ở chỗ TÁCH giải mã khỏi phân tích: `run` giải lại MỖI cặp (khung, vị trí lật) đúng một
lần cho hợp của mọi cổng và mọi luật, lưu path metric, metric tương quan kênh và cờ "ra đúng từ phát" của từng cặp;
`analyse` dựng lại kết cục của bất kỳ (cổng, luật, T) nào từ các mảng đó. Phép kiểm tái lập: (cổng đóng băng,
ba luật của bài) phải cho ĐÚNG từng số của tệp EXP-021 (số lỗi và sáu loại lỗi, T = 1…8, bốn SNR).

    python3 scripts/review_checks.py train --rep 1 --tag 20261201
    python3 scripts/review_checks.py run --snr 2.0 --tag 20261201
    python3 scripts/review_checks.py analyse --tag 20261201
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, time, pathlib, platform
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder
from polarlib.features import build_candidates_and_features_v2, label_in_candidates
from polarlib.flip_metrics import dscf_order, sequence_path_metric
from polarlib.mlp import MLPRanker
from polarlib.stats import PairedBinaryCounts, mcnemar_exact
from src.neural.failure_detector import LogisticDetector, fit_platt, _sigmoid
from collect_sc_errors import build_features as det_features, cp_ci
from regime_study import TOL, channel_metric, pick_alpha, load_config, tune_alpha_frozen
import cost_unit_weight as cu

N, K, DESIGN, T_MAX = 1024, 512, 2.0, 8
SNRS = (1.5, 2.0, 2.5, 3.0); FRAMES = (30000, 150000, 200000, 400000); TEST_SEED = 91001
TRAIN_SNRS, TRAIN_FR, VAL_FR = (1.5, 2.0, 2.5), (8400, 17500, 35000), (1800, 3750, 7500)
OUT = ROOT / "results" / "review_checks"; MODELS = OUT / "models"; RS = ROOT / "results" / "regime_study"
PROTOCOL = OUT / "PROTOCOL_EXP024_20261201.md"
TAU_SUP = 4.5                                      # mọi khung có min |LLR lá| dưới mức này được giữ LLR để xét cổng H
REPS = (0, 1, 2, 3)
SCL_FILES = {1.5: "scl_N1024_K512_L2_snr1p5_20261128.npz", 2.0: "scl_N1024_K512_L2_snr2_20261128.npz",
             2.5: "scl_N1024_K512_L2_snr2p5_20261128b.npz", 3.0: "scl_N1024_K512_L2_snr3_20261128b.npz"}


def proto_hash():
    return hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()


def stag(s):
    return f"{s:g}".replace(".", "p")


def tau_r():
    p = json.loads((ROOT / "results" / "gate_control" / "prepare_N1024_K512_20261129.json").read_text(encoding="utf-8"))
    assert p["hstar"] == "H_min"
    return float(p["gates"]["H_min"]["statistic_threshold"])


# ================================================================== P1: huấn luyện bản sao
def simulate(snr, frames, seed):
    info, frozen, _ = construct_ga(N, K, DESIGN, K / N)
    dec = SCDecoder(N, frozen); rng = np.random.default_rng(seed); sigma = ebn0_to_sigma(snr, K / N)
    X, y, A, F = [], [], [], []; done = 0
    while done < frames:
        B = min(2000, frames - done)
        bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), sigma, rng)
        u, d = dec.decode(llr)
        e = u[:, info] != bits; w = e.any(axis=1); a = np.abs(d[:, info])
        X.append(det_features(a, np.abs(llr))); y.append(w)
        A.append(a[w].astype(np.float32)); F.append(np.argmax(e[w], axis=1)); done += B
    return np.concatenate(X), np.concatenate(y), np.concatenate(A), np.concatenate(F)


def train_ranker(A, F, ga_info, alpha, seed):
    """như extra_config_train.train_ranker, hạt giống là tham số. Trả thêm số khung bị loại vì nhãn ngoài tập ứng viên."""
    cand, X = build_candidates_and_features_v2(A, ga_info, 32, 8, alpha)
    yl = label_in_candidates(cand, F).astype(np.int64); m = yl >= 0
    mu = X[m].reshape(-1, X.shape[2]).mean(0); sd = X[m].reshape(-1, X.shape[2]).std(0) + 1e-8
    model = MLPRanker(X.shape[2], 24, seed=seed); model.init_adam(); rng = np.random.default_rng(seed)
    Xl, yy = X[m], yl[m]
    for ep in range(60):
        p = rng.permutation(len(yy))
        for k in range(0, len(p), 512):
            sl = p[k:k + 512]
            _, grads, _ = model.loss_grad((Xl[sl] - mu) / sd, yy[sl]); model.adam_step(grads, lr=1e-3)
    return model, mu, sd, int(m.sum()), int((~m).sum())


def train(rep, tag):
    t0 = time.perf_counter(); info, _, ga_m = construct_ga(N, K, DESIGN, K / N); ga_info = ga_m[info]
    out = MODELS / f"rep{rep}"; out.mkdir(parents=True, exist_ok=True)
    if rep == 0:                                   # chỉ KIỂM dữ liệu đóng băng: nhãn nào bị loại; không ghi mô hình
        from src.utils.sc_error_dataset import load_split
        cfg = load_config(N, K); D = ROOT / "results" / "sc_error_dataset"; rep0 = {}
        for split in ("train", "val"):
            per = {}
            for s in TRAIN_SNRS:
                ds = load_split(D, N, K, s, split); m = ds.frame_error == 1
                A = ds.dec_llr_abs_info[m].astype(np.float32); F = np.argmax(ds.error_vector[m], axis=1)
                keep = _sigmoid(cfg["pa"] * cfg["det"].logits(ds.features[m]) + cfg["pb"]) > cfg["eta"]
                cand, _ = build_candidates_and_features_v2(A[keep], ga_info, 32, 8, 0.3)
                lab = label_in_candidates(cand, F[keep]) >= 0
                per[f"{s:g}"] = dict(frames_kept=int(len(ds.frame_error)), frames_simulated=int(ds.meta["frames_simulated"]), correct_frames_kept=int(ds.meta["correct_kept"]), correct_weight=float(ds.meta["correct_weight"]),
                                     error_frames=int(m.sum()), gated_error_frames=int(keep.sum()), first_error_in_pool=int(lab.sum()), outside_pool=int((~lab).sum()))
            tot = {k: sum(v[k] for v in per.values()) for k in ("error_frames", "gated_error_frames", "first_error_in_pool", "outside_pool")}
            rep0[split] = dict(by_snr=per, total=tot, pool_recall=tot["first_error_in_pool"] / tot["gated_error_frames"])
        j = dict(purpose="EXP-024 P2: audit of the frozen (1024,512) training data - labels dropped because the first error is outside the 32-candidate pool",
                 rep=0, data_seeds=dict(train=41001, val=41002), init_seed=42, gate=dict(platt_a=cfg["pa"], platt_b=cfg["pb"], eta=cfg["eta"]),
                 audit=rep0, protocol_sha256=proto_hash(), tag=tag)
        (out / "audit.json").write_text(json.dumps(j, indent=1), encoding="utf-8")
        print(json.dumps({k: v["total"] | {"pool_recall": round(v["pool_recall"], 4)} for k, v in rep0.items()})); return
    seed = 1000 + rep
    tr = [simulate(s, f, [43001, N, K, rep, i]) for i, (s, f) in enumerate(zip(TRAIN_SNRS, TRAIN_FR))]
    va = [simulate(s, f, [43002, N, K, rep, i]) for i, (s, f) in enumerate(zip(TRAIN_SNRS, VAL_FR))]
    Xtr = np.concatenate([t[0] for t in tr]); ytr = np.concatenate([t[1] for t in tr]).astype(float)
    Xva = np.concatenate([t[0] for t in va]); yva = np.concatenate([t[1] for t in va]).astype(float)
    pos_w = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    det = LogisticDetector(Xtr.shape[1], seed=seed); det.fit(Xtr, ytr, np.ones_like(ytr), pos_w, epochs=300, lr=0.05, batch=8192, seed=seed)
    zv = det.logits(Xva); pa, pb = fit_platt(zv, yva, np.ones_like(yva)); pv = _sigmoid(pa * zv + pb)
    best = None
    for eta in np.unique(np.round(pv, 6)):
        act = pv > eta; rec = (act & (yva == 1)).sum() / (yva == 1).sum()
        if rec >= 0.99:
            c = (float(act.mean()), float(eta)); best = c if best is None or c < best else best
    eta = best[1]; det.save(out / "gate.npz", extra=dict(N=N, K=K, rep=rep))
    gate_pass = lambda X: _sigmoid(pa * det.logits(X) + pb) > eta
    Atr = np.concatenate([t[2] for t in tr]); Ftr = np.concatenate([t[3] for t in tr]); ktr = gate_pass(Xtr[ytr == 1])
    Ava = np.concatenate([t[2] for t in va]); Fva = np.concatenate([t[3] for t in va]); kva = gate_pass(Xva[yva == 1])
    alpha_t, tab = pick_alpha(Ava[kva], Fva[kva])
    model, mu, sd, n_in, n_out = train_ranker(Atr[ktr], Ftr[ktr], ga_info, 0.3, seed)
    model.save(out / "ranker.npz", extra={"mu": mu, "sd": sd, "C": np.int64(32), "n_dscf": np.int64(8), "alpha": np.float64(0.3)})
    candv, _ = build_candidates_and_features_v2(Ava[kva], ga_info, 32, 8, 0.3); labv = label_in_candidates(candv, Fva[kva]) >= 0
    g = dict(purpose="EXP-024 P1: independent training replica of gate and ranker, (1024,512)", rep=rep, tag=tag, design_ebn0_db=DESIGN, train_snrs=list(TRAIN_SNRS),
             train_frames=list(TRAIN_FR), val_frames=list(VAL_FR), seeds=dict(train=[43001, N, K, rep], val=[43002, N, K, rep], init_and_shuffle=seed, test=TEST_SEED),
             train_error_frames=[int(t[1].sum()) for t in tr], val_error_frames=[int(v[1].sum()) for v in va], pos_weight=pos_w,
             gate_hyper=dict(optimizer="Adam", lr=0.05, epochs=300, batch=8192, loss="class-weighted binary cross-entropy"),
             platt_a=float(pa), platt_b=float(pb), eta=float(eta), val_activation=best[0], val_recall=float(((pv > eta) & (yva == 1)).sum() / (yva == 1).sum()),
             alpha_tuned=alpha_t, alpha_validation_table={str(k): v for k, v in tab.items()},
             ranker_hyper=dict(optimizer="Adam", lr=1e-3, epochs=60, batch=512, loss="softmax cross-entropy over the 32 candidates", hidden=24, features=10),
             gated_train_error_frames=int(ktr.sum()), ranker_train_frames=n_in, dropped_first_error_outside_pool=n_out,
             pool_recall_train=n_in / max(n_in + n_out, 1), pool_recall_val=float(labv.mean()), gated_val_error_frames=int(kva.sum()),
             protocol_sha256=proto_hash(), env=dict(python=platform.python_version(), numpy=np.__version__), elapsed_s=round(time.perf_counter() - t0, 1))
    (out / "gate.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    print(f"rep {rep}: errs {g['train_error_frames']} eta {eta:.6f} act_val {best[0]:.4f} alpha* {alpha_t} ranker on {n_in} (+{n_out} outside pool) [{g['elapsed_s']} s]")


def alpha_by_snr(rep, tag):
    """BỔ SUNG SAU KHI NHÌN SỐ (ghi ở mục lệch đề cương): α tốt nhất trên kiểm định TẠI TỪNG SNR cho một bản sao —
    chỉ dùng dữ liệu kiểm định. 1,5 / 2,0 / 2,5 dB: đúng luồng kiểm định của bản sao; 3,0 dB: luồng kiểm định mới
    [43002, N, K, rep, 3], 120 000 khung (như EXP-022 đã làm cho mô hình đóng băng)."""
    t0 = time.perf_counter(); out = MODELS / f"rep{rep}"
    if rep == 0:
        j = json.loads((RS / "alpha_validation_by_snr_N1024_K512_20261128.json").read_text(encoding="utf-8"))
        p3 = json.loads((ROOT / "results" / "gate_control" / "prepare_N1024_K512_20261129.json").read_text(encoding="utf-8"))["alpha_by_snr"]["G12"]["3"]
        res = {k: dict(best_alpha=v["best_alpha"], gated_error_frames=v["gated_error_frames"]) for k, v in j["by_snr"].items()}
        res["3"] = dict(best_alpha=p3["best_alpha"], gated_error_frames=p3["gated_error_frames"], source="EXP-023 prepare (validation stream [41002, 1024, 3])")
        src = "regime_study/alpha_validation_by_snr_N1024_K512_20261128.json + gate_control/prepare_N1024_K512_20261129.json"
    else:
        g = json.loads((out / "gate.json").read_text(encoding="utf-8")); det, _ = LogisticDetector.load(out / "gate.npz"); res = {}
        for i, (s, f) in enumerate(zip(SNRS, VAL_FR + (120000,))):
            X, y, A, F = simulate(s, f, [43002, N, K, rep, i]); keep = _sigmoid(g["platt_a"] * det.logits(X[y]) + g["platt_b"]) > g["eta"]
            best, tab = pick_alpha(A[keep], F[keep])
            res[f"{s:g}"] = dict(best_alpha=best, gated_error_frames=int(keep.sum()), frames=f, table={str(k): v for k, v in tab.items()})
        src = "validation streams [43002, N, K, rep, i]"
    (out / "alpha_by_snr.json").write_text(json.dumps(dict(purpose="EXP-024 (post hoc, validation data only): per-SNR validation optimum of the DSCF alpha", rep=rep, tag=tag,
                                                           by_snr=res, source=src, protocol_sha256=proto_hash(), elapsed_s=round(time.perf_counter() - t0, 1)), indent=1), encoding="utf-8")
    print(f"rep {rep}: " + " ".join(f"{k}:{v['best_alpha']}({v['gated_error_frames']})" for k, v in res.items()))


def alpha_snr(rep, snr):
    """α tối ưu kiểm định tại SNR đó của một bản sao (tệp alpha_by_snr.json); None nếu chưa tính."""
    p = MODELS / f"rep{rep}" / "alpha_by_snr.json"
    return float(json.loads(p.read_text(encoding="utf-8"))["by_snr"][f"{snr:g}"]["best_alpha"]) if p.exists() else None


def load_reps():
    R = {}
    cfg = load_config(N, K); a0, _ = tune_alpha_frozen(N, K, cfg)
    R[0] = dict(det=cfg["det"], pa=cfg["pa"], pb=cfg["pb"], eta=cfg["eta"], ranker=cfg["ranker"], z=cfg["z"], alpha=float(a0))
    for r in REPS[1:]:
        d = MODELS / f"rep{r}"
        if (d / "gate.json").exists():
            g = json.loads((d / "gate.json").read_text(encoding="utf-8")); det, _ = LogisticDetector.load(d / "gate.npz"); rk, z = MLPRanker.load(d / "ranker.npz")
            R[r] = dict(det=det, pa=g["platt_a"], pb=g["platt_b"], eta=g["eta"], ranker=rk, z=z, alpha=float(g["alpha_tuned"]))
    return R


# ================================================================== chạy trên luồng thử
def run(snr, tag, max_frames=None):
    idx = SNRS.index(snr); n_frames = min(FRAMES[idx], max_frames or 10 ** 9); R = load_reps(); reps = sorted(R); TR = tau_r()
    info, frozen, ga_m = construct_ga(N, K, DESIGN, K / N); ga_info = ga_m[info]; dec = SCDecoder(N, frozen); sigma = ebn0_to_sigma(snr, K / N)
    rng = np.random.default_rng([TEST_SEED, N, idx]); t0 = time.perf_counter(); done = 0
    W, MN, ACT, KI, KL, KB = [], [], [], [], [], []
    while done < n_frames:                              # ---- pha 1: lượt SC đầu của MỌI khung
        B = min(1000, n_frames - done); bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), sigma, rng); u0, d0 = dec.decode(llr)
        wrong = np.any(u0[:, info] != bits, axis=1); a_dec = np.abs(d0[:, info]); X = det_features(a_dec, np.abs(llr))
        act = np.stack([_sigmoid(R[r]["pa"] * R[r]["det"].logits(X) + R[r]["pb"]) > R[r]["eta"] for r in reps], axis=1)
        mn = X[:, 0].astype(np.float64); keep = act.any(axis=1) | (mn < TAU_SUP)
        W.append(wrong); MN.append(mn); ACT.append(act); k = np.where(keep)[0]
        KI.append((k + done).astype(np.int64)); KL.append(llr[k].astype(np.float32)); KB.append(np.packbits(bits[k], axis=1)); done += B
        if (done // 1000) % 50 == 0 or done >= n_frames:
            print(f"  pha 1 {snr} dB {done}/{n_frames} [{time.perf_counter() - t0:.0f}s] SC {np.concatenate(W).mean():.5f} giữ {sum(len(x) for x in KI) / done:.3f}", flush=True)
    wrong_all = np.concatenate(W); mn_all = np.concatenate(MN); act_all = np.concatenate(ACT); KI = np.concatenate(KI); KL = np.concatenate(KL); KB = np.concatenate(KB)
    k0 = int(act_all[:, 0].sum()); srt = np.sort(mn_all)
    tau_a = float((srt[k0 - 1] + srt[k0]) / 2) if 0 < k0 < n_frames else float("inf")
    assert tau_a < TAU_SUP and TR < TAU_SUP, (tau_a, TR)
    union_all = act_all.any(axis=1) | (mn_all < TR) | (mn_all < tau_a)
    pos_in_keep = np.full(n_frames, -1, dtype=np.int64); pos_in_keep[KI] = np.arange(len(KI))
    U = np.where(union_all)[0]; assert np.all(pos_in_keep[U] >= 0); nU = U.size
    alphas = sorted({0.3, 0.5} | {R[r]["alpha"] for r in reps} | {a for a in (alpha_snr(r, snr) for r in reps) if a is not None})
    rules = [f"d{a:g}" for a in alphas] + [f"r{r}" for r in reps]
    PMAX = 8 * len(rules) + 1
    st = dict(wrong0=np.zeros(nU, bool), fe=np.full(nU, -1, np.int16), inpool=np.zeros(nU, bool), pm0=np.zeros(nU), m0=np.zeros(nU), mt=np.zeros(nU),
              P=np.full((nU, PMAX), -1, np.int16), PM=np.full((nU, PMAX), np.inf), MC=np.full((nU, PMAX), np.inf), OK=np.zeros((nU, PMAX), bool))
    orders = {ru: np.zeros((nU, T_MAX), np.int16) for ru in rules}; n_dec = 0
    for c0 in range(0, nU, 500):                         # ---- pha 2: giải lại mỗi cặp (khung, vị trí) đúng một lần
        sl = slice(c0, min(c0 + 500, nU)); kk = pos_in_keep[U[sl]]; llr = KL[kk]; bits = np.unpackbits(KB[kk], axis=1)[:, :K]; n = llr.shape[0]
        u0, d0 = dec.decode(llr); e0 = u0[:, info] != bits; wrong = e0.any(axis=1); a_dec = np.abs(d0[:, info])
        assert np.array_equal(wrong, wrong_all[U[sl]])
        fe = np.where(wrong, np.argmax(e0, axis=1), -1); l64 = llr.astype(np.float64)
        st["wrong0"][sl] = wrong; st["fe"][sl] = fe; st["pm0"][sl] = sequence_path_metric(u0, d0)
        st["mt"][sl] = channel_metric(bits, info, N, l64); st["m0"][sl] = channel_metric(u0[:, info], info, N, l64)
        od = {}
        for a in alphas:
            od[f"d{a:g}"] = dscf_order(a_dec, a)[:, :T_MAX]
        for r in reps:
            z = R[r]["z"]; cand, Xf = build_candidates_and_features_v2(a_dec, ga_info, int(z["C"]), int(z["n_dscf"]), float(z["alpha"]))
            o = np.argsort(-R[r]["ranker"].logits((Xf - z["mu"]) / z["sd"]), axis=1, kind="stable")
            od[f"r{r}"] = np.take_along_axis(cand, o, axis=1)[:, :T_MAX]
            if r == reps[0]:
                st["inpool"][sl] = (cand == fe[:, None]).any(axis=1)        # tập ứng viên chỉ phụ thuộc LLR và α = 0,3: chung cho mọi bản sao
        for ru in rules:
            orders[ru][sl] = od[ru]
        allp = np.concatenate([od[ru] for ru in rules] + [np.where(fe >= 0, fe, K)[:, None]], axis=1).astype(np.int64)
        allp = np.sort(allp, axis=1); dup = np.zeros_like(allp, dtype=bool); dup[:, 1:] = allp[:, 1:] == allp[:, :-1]
        allp[dup] = K; allp = np.sort(allp, axis=1); valid = allp < K
        st["P"][sl] = np.where(valid, allp, -1)
        fi, ci = np.nonzero(valid); pi = allp[fi, ci]
        for b0 in range(0, fi.size, 2000):
            f, p, cc = fi[b0:b0 + 2000], pi[b0:b0 + 2000], ci[b0:b0 + 2000]
            ut, dt = dec.decode(llr[f], flip_pos=info[p]); n_dec += f.size
            st["PM"][c0 + f, cc] = sequence_path_metric(ut, dt); st["MC"][c0 + f, cc] = channel_metric(ut[:, info], info, N, l64[f])
            st["OK"][c0 + f, cc] = ~np.any(ut[:, info] != bits[f], axis=1)
        if (c0 // 500) % 20 == 0 or sl.stop >= nU:
            print(f"  pha 2 {snr} dB {sl.stop}/{nU} [{time.perf_counter() - t0:.0f}s] lượt giải lại {n_dec}", flush=True)
    d = dict(frames=np.int64(n_frames), snr=np.float64(snr), wrong_all=np.packbits(wrong_all), mn_all=mn_all.astype(np.float32), act_all=np.packbits(act_all, axis=0),
             reps=np.array(reps), rules=np.array(rules), alphas=np.array(alphas), rep_alpha=np.array([R[r]["alpha"] for r in reps]), U=U.astype(np.int64),
             tau_r=np.float64(TR), tau_a=np.float64(tau_a), tau_sup=np.float64(TAU_SUP), n_redecodes=np.int64(n_dec), elapsed=np.float64(time.perf_counter() - t0),
             seed=np.array([TEST_SEED, N, idx]), protocol_sha256=np.array(proto_hash()), **st)
    for ru in rules:
        d[f"ord_{ru}"] = orders[ru]
    np.savez_compressed(OUT / f"frames_snr{stag(snr)}_{tag}.npz", **d)
    print(f"# saved frames_snr{stag(snr)}_{tag}.npz: {n_frames} khung, hợp {nU}, {n_dec} lượt giải lại, tau_a {tau_a:.5f} ({k0} khung), {time.perf_counter() - t0:.0f} s")


# ================================================================== phân tích
class Point:
    """một điểm SNR: dựng kết cục của (cổng, luật, T) từ các mảng đã lưu."""

    def __init__(self, snr, tag):
        z = np.load(OUT / f"frames_snr{stag(snr)}_{tag}.npz"); self.z = z; self.snr = snr; self.n = int(z["frames"])
        self.wrong_all = np.unpackbits(z["wrong_all"])[:self.n].astype(bool); self.mn = z["mn_all"].astype(np.float64)
        self.reps = [int(r) for r in z["reps"]]; self.rules = [str(r) for r in z["rules"]]; self.rep_alpha = {r: float(a) for r, a in zip(self.reps, z["rep_alpha"])}
        self.rep_alpha_snr = {r: alpha_snr(r, snr) for r in self.reps}
        act = np.unpackbits(z["act_all"], axis=0)[:self.n].astype(bool); self.U = z["U"]; self.tau_r = float(z["tau_r"]); self.tau_a = float(z["tau_a"])
        self.gates = {f"L{r}": act[:, i] for i, r in enumerate(self.reps)}
        self.gates["Hr"] = self.mn < self.tau_r; self.gates["Ha"] = self.mn < self.tau_a
        self.wrong0 = z["wrong0"]; self.fe = z["fe"].astype(np.int64); self.inpool = z["inpool"]; self.pm0 = z["pm0"]; self.m0 = z["m0"]; self.mt = z["mt"]
        P, PM, MC, OK = z["P"].astype(np.int64), z["PM"], z["MC"], z["OK"]; nU = self.U.size; rows = np.arange(nU)
        gpos = np.where(self.fe >= 0, np.argmax(P == self.fe[:, None], axis=1), 0)                 # lượt lật đúng bit lỗi đầu ("thần")
        self.g1 = self.wrong0 & OK[rows, gpos] & (P[rows, gpos] == self.fe)
        self.ob = self.wrong0 & self.g1 & (self.m0 < self.mt - TOL)                                # lượt gốc đứng trước từ phát
        self.L = {}
        for ru in self.rules:
            o = z[f"ord_{ru}"].astype(np.int64); J = np.argmax(P[:, None, :] == o[:, :, None], axis=2)
            assert np.all(np.take_along_axis(P, J, axis=1) == o)
            hit = o == self.fe[:, None]
            self.L[ru] = dict(PM=np.concatenate([self.pm0[:, None], np.take_along_axis(PM, J, axis=1)], axis=1),
                              MC=np.concatenate([self.m0[:, None], np.take_along_axis(MC, J, axis=1)], axis=1),
                              BAD=np.concatenate([self.wrong0[:, None], ~np.take_along_axis(OK, J, axis=1)], axis=1),
                              pos=np.where(hit.any(axis=1), np.argmax(hit, axis=1), 10 ** 6))

    def rule_of(self, name, gate):
        """tên luật → khoá: 'D0.3'; 'Da' (α* GỘP của bản sao gắn với cổng); 'Ds' (α tối ưu kiểm định TẠI SNR này của bản sao đó);
        'D0.5' (α của bản thảo); 'R' (bộ xếp hạng của bản sao)."""
        r = int(gate[1:]) if gate.startswith("L") else 0
        return {"D0.3": "d0.3", "Da": f"d{self.rep_alpha[r]:g}", "Ds": f"d{self.rep_alpha_snr[r]:g}", "D0.5": "d0.5", "R": f"r{r}"}[name]

    def outcome(self, gate, rule, T, q=None):
        """trả (W_all (n,) bool: khung ra sai; dict số đếm sáu loại; sel, mảng trên hợp). q: làm tròn PM về lưới 2^-q."""
        aU = self.gates[gate][self.U]; L = self.L[rule]; PM = L["PM"][:, :1 + T]
        if q is not None:
            PM = np.round(PM * 2.0 ** q) / 2.0 ** q
        sel = np.argmin(PM, axis=1); nw = np.take_along_axis(L["BAD"][:, :1 + T], sel[:, None], axis=1)[:, 0]
        w0, g1, ob = self.wrong0, self.g1, self.ob; in_list = L["pos"] < T; ok1 = w0 & g1 & ~ob
        rank = ok1 & ~in_list; pmc = ok1 & in_list & nw; harm = ~w0 & nw; multi = w0 & ~g1
        if q is None:                                                    # các khẳng định của regime_study.py
            assert not np.any(aU & ob & ~nw) and not np.any(aU & multi & ~nw) and not np.any(aU & rank & ~nw)
            assert not np.any(aU & pmc & (sel == 0))
        Wall = self.wrong_all & ~self.gates[gate]; Wall[self.U[aU & nw]] = True
        miss = int((self.wrong_all & ~self.gates[gate]).sum())
        c = dict(miss=miss, multi=int((aU & multi).sum()), ml0=int((aU & ob).sum()), rank=int((aU & rank).sum()), pm=int((aU & pmc).sum()), harm=int((aU & harm).sum()))
        c["fe"] = int(Wall.sum()); c["floor"] = c["miss"] + c["multi"] + c["ml0"]
        if q is None:
            assert c["fe"] == c["floor"] + c["rank"] + c["pm"] + c["harm"], c
        return Wall, c, sel, aU, nw


def mcn(wa, wb):
    n01 = int((~wa & wb).sum()); n10 = int((wa & ~wb).sum()); n11 = int((wa & wb).sum()); n00 = wa.size - n01 - n10 - n11
    return dict(fe_a=int(wa.sum()), fe_b=int(wb.sum()), a_only_wrong=n10, b_only_wrong=n01, p=float(mcnemar_exact(PairedBinaryCounts(n00, n01, n10, n11))))


def mixture(wa, WB, cost_a, cost_b):
    """A (một cấu hình) so với B trộn hai ngân sách kề nhau T', T'+1 ở cùng chi phí KỲ VỌNG. WB: (n, 8); cost_b: list 8 phần tử."""
    if cost_a < cost_b[0] or cost_a > cost_b[-1]:
        return None
    Tl = max(T for T in range(1, 9) if cost_b[T - 1] <= cost_a + 1e-12)
    th, Th = (0.0, 8) if Tl == 8 else ((cost_a - cost_b[Tl - 1]) / (cost_b[Tl] - cost_b[Tl - 1]), Tl + 1)
    wa = wa.astype(np.float64); wb = th * WB[:, Th - 1] + (1 - th) * WB[:, Tl - 1]
    d = wa - wb; n = d.size; mean = float(d.mean()); se = float(d.std(ddof=1) / math.sqrt(n)); zz = mean / se if se > 0 else 0.0
    return dict(budget=cost_a, T_low=Tl, T_high=Th, theta=th, fer_a=float(wa.mean()), fer_mix=float(wb.mean()), rel_diff=float(wa.mean() / wb.mean() - 1),
                risk_diff=mean, se=se, ci95=[mean - 1.959964 * se, mean + 1.959964 * se], z=zz, p=math.erfc(abs(zz) / math.sqrt(2)))


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return [float(x) for x in adj]


def analyse(tag):
    ref = {(float(r["snr"]), r["method"], int(r["T"])): r for r in csv.DictReader(open(RS / "N1024_K512_20261128.csv", newline="", encoding="utf-8"))}
    info, _, _ = construct_ga(N, K, DESIGN, K / N)
    res = dict(purpose="EXP-024 analysis (review checks for P01 v7.3 -> v7.4)", tag=tag, protocol_sha256=proto_hash(), N=N, K=K, stream=[TEST_SEED, N, "idx"],
               classification="MEASURED_IN_MIRROR (stream 91001, exploratory) + DERIVED (operation counts)", points={})
    rows, pairs, repro_bad = [], [], 0
    GATE_KIND = {"L0": "L12", "L1": "L12", "L2": "L12", "L3": "L12", "Hr": "H", "Ha": "H"}; NAMES = ("D0.3", "Da", "Ds", "D0.5", "R")
    for s in SNRS:
        if not (OUT / f"frames_snr{stag(s)}_{tag}.npz").exists():
            continue
        Pt = Point(s, tag); n = Pt.n; sc_err = int(Pt.wrong_all.sum()); pt = dict(frames=n, sc_errors=sc_err, tau_r=Pt.tau_r, tau_a=Pt.tau_a, reps=Pt.reps,
                                                                           rep_alpha=Pt.rep_alpha, union=int(Pt.U.size), redecodes=int(Pt.z["n_redecodes"]), elapsed_s=float(Pt.z["elapsed"]))
        gates = [g for g in ("L0", "L1", "L2", "L3", "Hr", "Ha") if g in Pt.gates]
        W = {}; C = {}; act = {}
        for g in gates:
            a = float(Pt.gates[g].mean()); act[g] = a
            for name in NAMES:
                ru = Pt.rule_of(name, g); Wm = np.zeros((n, T_MAX), bool)
                for T in range(1, T_MAX + 1):
                    Wall, c, sel, aU, nw = Pt.outcome(g, ru, T); Wm[:, T - 1] = Wall
                    crule = "R" if name == "R" else "D"; lo, hi = cp_ci(c["fe"], n)
                    row = dict(snr=s, gate=g, rule=name, rule_key=ru, T=T, frames=n, sc_errors=sc_err, activation_rate=a, recall=1 - c["miss"] / sc_err,
                               fe=c["fe"], fer=c["fe"] / n, fer_lo=lo, fer_hi=hi, err_miss=c["miss"], err_multi=c["multi"], err_ml0=c["ml0"], err_rank=c["rank"],
                               err_pm=c["pm"], err_harm=c["harm"], floor=c["floor"], C_m=cu.cm(N, K, crule, a, T) if GATE_KIND[g] == "L12" else "",
                               C_f=cu.gated_cf(GATE_KIND[g], crule, N, K, T, a))
                    rows.append(row); C[(g, name, T)] = row
                W[(g, name)] = Wm
            # tái lập EXP-021 (cổng đóng băng, ba luật của bài)
            if g == "L0":
                for name, m in (("D0.3", "dscf"), ("Da", "dscf_a"), ("R", "nn2")):
                    for T in range(1, T_MAX + 1):
                        r0 = ref[(s, m, T)]; c = C[(g, name, T)]
                        ok = all(int(r0[k0]) == c[k1] for k0, k1 in (("fe_end", "fe"), ("err_miss", "err_miss"), ("err_multi", "err_multi"), ("err_ml0", "err_ml0"),
                                                                    ("err_rank", "err_rank"), ("err_pm", "err_pm"), ("err_harm", "err_harm")))
                        ok = ok and abs(float(r0["activation_rate"]) - c["activation_rate"]) < 1e-12 and abs(float(r0["cost_multiplier"]) - c["C_m"]) < 1e-9
                        repro_bad += (not ok)
        pt["activation"] = act
        pt["recall"] = {g: C[(g, "Da", 4)]["recall"] for g in gates}
        # ---- P1: bản sao
        p1 = {}
        for g in [g for g in gates if g.startswith("L")]:
            d = dict(alpha_tuned=Pt.rep_alpha[int(g[1:])], alpha_this_snr=Pt.rep_alpha_snr[int(g[1:])], activation=act[g], recall=C[(g, "Da", 4)]["recall"],
                     fe={k: C[(g, k, 4)]["fe"] for k in NAMES}, C_f={k: C[(g, k, 4)]["C_f"] for k in ("Da", "R")}, C_m={k: C[(g, k, 4)]["C_m"] for k in ("Da", "R")},
                     floor=C[(g, "R", 4)]["floor"], floor_share_R=C[(g, "R", 4)]["floor"] / C[(g, "R", 4)]["fe"],
                     classes={k: {c: C[(g, k, 4)][f"err_{c}"] for c in ("miss", "multi", "ml0", "rank", "pm", "harm")} for k in NAMES})
            for a_, b_, key in (("Da", "R", "R_vs_Da"), ("D0.3", "R", "R_vs_D0.3"), ("D0.3", "Da", "Da_vs_D0.3"), ("Ds", "R", "R_vs_Ds"), ("D0.5", "R", "R_vs_D0.5")):
                q = mcn(W[(g, a_)][:, 3], W[(g, b_)][:, 3]); q["rel_diff"] = q["fe_b"] / q["fe_a"] - 1; d[f"eqT_{key}"] = q
                pairs.append(dict(snr=s, kind="equal_T", gate=g, a=a_, b=b_, T_a=4, T_b=4, **q))
            q = mcn(W[(g, "Da")][:, 4], W[(g, "R")][:, 3]); q["rel_diff"] = q["fe_b"] / q["fe_a"] - 1; d["R_T4_vs_Da_T5"] = q
            for scope in ("C_m", "C_f"):
                for comp in ("Da", "D0.3", "Ds", "D0.5"):
                    mx = mixture(W[(g, "R")][:, 3], W[(g, comp)], C[(g, "R", 4)][scope], [C[(g, comp, T)][scope] for T in range(1, 9)])
                    d[f"eqB_{scope}_R_vs_{comp}"] = mx
            q = mcn(W[(g, "Ds")][:, 4], W[(g, "R")][:, 3]); q["rel_diff"] = q["fe_b"] / q["fe_a"] - 1; d["R_T4_vs_Ds_T5"] = q
            p1[g] = d
        pt["P1_replicas"] = p1
        # ---- P2: độ phủ của tập ứng viên (không phụ thuộc bản sao; báo cho cổng đóng băng)
        aU = Pt.gates["L0"][Pt.U]; w0 = Pt.wrong0 & aU; elig = w0 & Pt.g1 & ~Pt.ob; Lr = Pt.L["r0"]; rankR = elig & ~(Lr["pos"] < 4)
        pt["P2_pool"] = dict(gated_sc_wrong=int(w0.sum()), first_error_in_pool=int((w0 & Pt.inpool).sum()), pool_recall=float((w0 & Pt.inpool).sum() / w0.sum()),
                             winnable=int(elig.sum()), winnable_in_pool=int((elig & Pt.inpool).sum()), pool_recall_winnable=float((elig & Pt.inpool).sum() / max(elig.sum(), 1)),
                             rank_R_T4=int(rankR.sum()), rank_R_T4_outside_pool=int((rankR & ~Pt.inpool).sum()), rank_R_T4_inside_pool=int((rankR & Pt.inpool).sum()),
                             rank_R_T8=int((elig & ~(Lr["pos"] < 8)).sum()), rank_R_T8_outside_pool=int((elig & ~(Lr["pos"] < 8) & ~Pt.inpool).sum()))
        # ---- P3: hoà PM
        p3 = {}
        for name in ("D0.3", "Da", "R"):
            ru = Pt.rule_of(name, "L0"); L = Pt.L[ru]
            for T in (4, 8):
                PM = L["PM"][aU][:, :1 + T]; MC = L["MC"][aU][:, :1 + T]; srt = np.sort(PM, axis=1); gap = srt[:, 1] - srt[:, 0]
                d = dict(decisions=int(PM.shape[0]), exact_ties=int((gap == 0).sum()), gap_below_1e_6=int((gap < 1e-6).sum()), gap_below_1e_3=int((gap < 1e-3).sum()),
                         min_gap=float(gap.min()), argmin_disagreements_pm_vs_channel_metric=int((np.argmin(PM, axis=1) != np.argmin(MC, axis=1)).sum()),
                         max_abs_dev_identity=float(np.abs((PM - PM[:, :1]) - (MC - MC[:, :1])).max()))
                if T == 4:
                    base = Pt.outcome("L0", ru, T)[0]; qd = {}
                    for q in (3, 2, 1, 0):
                        Wq, cq, selq, _, _ = Pt.outcome("L0", ru, T, q=q); PMq = np.round(PM * 2.0 ** q) / 2.0 ** q; sq = np.sort(PMq, axis=1)
                        qd[f"q{q}"] = dict(frames_with_tied_minimum=int((sq[:, 1] == sq[:, 0]).sum()), outcome_changed=int((Wq != base).sum()), fe=int(Wq.sum()), fe_float=int(base.sum()))
                    d["rounded_pm"] = qd
                p3[f"{name}_T{T}"] = d
        el = aU & Pt.wrong0 & Pt.g1; gap0 = np.abs(Pt.m0[el] - Pt.mt[el])            # lượt gốc so với từ phát (định nghĩa loại ML0)
        p3["first_pass_vs_transmitted_word"] = dict(frames=int(el.sum()), min_abs_metric_gap=float(gap0.min()) if gap0.size else None,
                                                    gap_below_1e_4=int((gap0 < 1e-4).sum()), tolerance_used=TOL)
        pt["P3_ties"] = p3
        # ---- P4: cổng nhẹ
        p4 = {}; scl = None
        if (RS / SCL_FILES[s]).exists():
            zz = np.load(RS / SCL_FILES[s]); ns = int(zz["frames"]); scl = np.unpackbits(zz["wrong"])[:ns].astype(bool)
            pt["scl2"] = dict(file=SCL_FILES[s], frames=ns, fe=int(scl.sum()), fer=float(scl.mean()), C_f=cu.scl_cf(N, K, 2), C_f_late=cu.scl_cf(N, K, 2, cu.UNIT, info, True))
        for g in ("L0", "Hr", "Ha"):
            d = dict(tau=None if g == "L0" else (Pt.tau_r if g == "Hr" else Pt.tau_a), activation=act[g], recall=C[(g, "Da", 4)]["recall"], miss=C[(g, "Da", 4)]["err_miss"],
                     gate_cost_sc=cu.wsum(cu.gate_items(GATE_KIND[g], N, K), cu.UNIT) / cu.S_of(N))
            for name in ("D0.3", "Da", "Ds", "R"):
                c4 = C[(g, name, 4)]; d[name] = dict(fe=c4["fe"], fer=c4["fer"], C_f=c4["C_f"], classes={c: c4[f"err_{c}"] for c in ("miss", "multi", "ml0", "rank", "pm", "harm")},
                                                     fe_T={T: C[(g, name, T)]["fe"] for T in range(1, 9)}, C_f_T={T: C[(g, name, T)]["C_f"] for T in range(1, 9)})
                if g != "L0":
                    q = mcn(W[("L0", name)][:, 3], W[(g, name)][:, 3]); q["rel_diff"] = q["fe_b"] / q["fe_a"] - 1; d[name]["vs_L0_same_rule_T4"] = q
                    pairs.append(dict(snr=s, kind="gate", gate=g, a=f"L0/{name}", b=f"{g}/{name}", T_a=4, T_b=4, **q))
                if scl is not None:
                    for T in (2, 4, 8):
                        q = mcn(W[(g, name)][:ns, T - 1], scl); d[name][f"vs_scl2_T{T}"] = dict(fe_gated=q["fe_a"], fe_scl=q["fe_b"], gated_only_wrong=q["a_only_wrong"],
                                                                                              scl_only_wrong=q["b_only_wrong"], p=q["p"], C_f_gated=C[(g, name, T)]["C_f"])
            p4[g] = d
        pt["P4_gates"] = p4
        # ---- P5: so cùng ngân sách kỳ vọng với số đếm bản 3 (cổng đóng băng) — thay bảng của EXP-021
        eb = {}
        for comp in ("Da", "D0.3", "Ds"):
            for scope in ("C_m", "C_f"):
                for T in (1, 2, 4, 8):
                    mx = mixture(W[("L0", "R")][:, T - 1], W[("L0", comp)], C[("L0", "R", T)][scope], [C[("L0", comp, Tb)][scope] for Tb in range(1, 9)])
                    if mx is not None:
                        eb[f"R@T{T}|{comp}|{scope}"] = mx
        pt["equal_expected_budget_L0"] = eb
        res["points"][f"{s:g}"] = pt
        print(f"== {s} dB: {n} khung; hợp {Pt.U.size}; tau_a {Pt.tau_a:.4f}; act " + " ".join(f"{g}:{act[g]:.4f}" for g in gates))
        for g in gates:
            print(f"   {g}: " + " ".join(f"{k} {C[(g, k, 4)]['fe']}" for k in NAMES) + f" | recall {C[(g, 'Da', 4)]['recall']:.4f} | C_f D {C[(g, 'Da', 4)]['C_f']:.3f} R {C[(g, 'R', 4)]['C_f']:.3f}")
    # Holm cho điểm cuối chính của P4 (Ha, luật Da, T = 4, bốn SNR) và cho Hr
    for g in ("Ha", "Hr"):
        ks = [k for k in res["points"] if g in res["points"][k]["P4_gates"]]
        adj = holm([res["points"][k]["P4_gates"][g]["Da"]["vs_L0_same_rule_T4"]["p"] for k in ks])
        for k, a in zip(ks, adj):
            res["points"][k]["P4_gates"][g]["Da"]["vs_L0_same_rule_T4"]["p_holm"] = a
    res["reproduction_of_EXP021"] = dict(rows_compared=3 * T_MAX * len(res["points"]), mismatches=int(repro_bad),
                                         what="gate L0 with D0.3, D0.5 and R: fe and six classes, T = 1..8, plus activation rate and C_m")
    assert repro_bad == 0, f"KHÔNG tái lập EXP-021: {repro_bad} dòng lệch"
    (OUT / f"analysis_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(OUT / f"variants_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(OUT / f"pairs_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0].keys())); w.writeheader(); w.writerows(pairs)
    print(f"# saved analysis_{tag}.json, variants_{tag}.csv ({len(rows)} dòng), pairs_{tag}.csv; tái lập EXP-021: {res['reproduction_of_EXP021']}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train"); a.add_argument("--rep", type=int, required=True); a.add_argument("--tag", required=True)
    a = sub.add_parser("run"); a.add_argument("--snr", type=float, required=True); a.add_argument("--tag", required=True); a.add_argument("--frames", type=int, default=None)
    a = sub.add_parser("analyse"); a.add_argument("--tag", required=True)
    a = sub.add_parser("alpha"); a.add_argument("--rep", type=int, required=True); a.add_argument("--tag", required=True)
    args = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "alpha":
        alpha_by_snr(args.rep, args.tag)
    elif args.cmd == "train":
        train(args.rep, args.tag)
    elif args.cmd == "run":
        run(args.snr, args.tag, args.frames)
    else:
        analyse(args.tag)


if __name__ == "__main__":
    main()

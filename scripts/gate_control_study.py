"""EXP-023 (29/11/2026): đối chứng cổng không học (Q1), xác nhận trên luồng độc lập với kiểm định không-kém (Q2),
mã khác (Q3) và ngưỡng cổng theo SNR (phụ lục 2). Đề cương viết trước khi chạy:
    results/gate_control/PROTOCOL_EXP023_20261129.md            (chính)
    results/gate_control/PROTOCOL_EXP023_ADDENDUM_20261129.md   (thêm hai mã)
    results/gate_control/PROTOCOL_EXP023_ADDENDUM2_20261129.md  (ngưỡng theo SNR)
Mọi tệp kết quả ghi lại SHA-256 của đề cương.

Năm cấu hình (đối số --cfg):
    A  (1024, 512), luồng thử 91001 của EXP-021/022                          — giai đoạn 1 (thăm dò cho cổng mới)
    B  (1024, 512), luồng MỚI [93001, 1024, 512, idx]                         — giai đoạn 2 (xác nhận)
    C  (512, 256),  luồng thử của mã này trong EXP-021 [91001, 512, 256, idx]  — giai đoạn 3
    D  (1024, 768), [91001, 1024, 768, idx]                                    — giai đoạn 4 (phụ lục)
    E  (1024, 256), [91001, 1024, 256, idx]                                    — giai đoạn 5 (phụ lục)
Bốn điểm SNR của một mã = điểm thiết kế GA − 0,5; +0; +0,5; +1,0 dB.

Cổng: G12, G7, G5, G3 (hồi quy logistic, như EXP-022) và bảy cổng KHÔNG HỌC H_j = một ngưỡng trên một thống kê.
H* = H_j có tỉ lệ kích hoạt kiểm định nhỏ nhất (chọn trên kiểm định). Trên luồng thử chỉ đo G12, G7, G5, G3 và H*.

Điều mới so với gate_study.py: ngoài kết cục ở ngưỡng THIẾT KẾ, script lưu ĐIỂM SỐ liên tục của G7 và H* cho mọi
khung nằm trong một "tập phủ" rộng (ngưỡng lỏng đặt trên kiểm định) cùng kết cục giải lại của các khung đó, để dựng
được đường cong vận hành và so hai cổng ở CÙNG chi phí / CÙNG tỉ lệ kích hoạt mà không phải giải mã lại.
Khung trong hợp các kích hoạt thiết kế được giải lại tới T = 8 (tầng A); phần còn lại của tập phủ tới T = 4 (tầng B).

    python3 scripts/gate_control_study.py prepare  --code 1024 512 --tag 20261129      (cổng, ngưỡng, α — chỉ dùng kiểm định)
    python3 scripts/gate_control_study.py prepare2 --code 1024 512 --tag 20261129      (ngưỡng theo SNR — phụ lục 2)
    python3 scripts/gate_control_study.py run --cfg A --snr 2.5 --tag 20261129
    python3 scripts/gate_control_study.py analyse --cfg A --tag 20261129
Kết quả (tệp MỚI): results/gate_control/…
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, time, pathlib, platform
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from scipy.stats import norm
from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder
from polarlib.flip_metrics import dscf_order, sequence_path_metric
from polarlib.stats import PairedBinaryCounts, mcnemar_exact
from src.neural.failure_detector import LogisticDetector, fit_platt, _sigmoid
from collect_sc_errors import build_features as det_features, cp_ci
from regime_study import TOL, channel_metric, pick_alpha, load_config, ALPHA_GRID
from cost_full_scope import select_cmp, topm, scl_cost

OUT = ROOT / "results" / "gate_control"; DS = ROOT / "results" / "sc_error_dataset"; RS = ROOT / "results" / "regime_study"
PROTOCOL = OUT / "PROTOCOL_EXP023_20261129.md"
FEAT = ["min", "mean", "std", "n<0.5", "n<1", "n<2", "q5", "q10", "q25", "q50", "ch_min", "ch_mean"]
LOGI = {"G12": list(range(12)), "G7": [0, 1, 3, 4, 5, 10, 11], "G5": [0, 1, 3, 4, 5], "G3": [0, 1, 4]}
HDIR = {0: -1, 1: -1, 3: +1, 4: +1, 5: +1, 10: -1, 11: -1}        # dấu: điểm số = dấu × thống kê; điểm cao = đáng ngờ hơn
T_A, T_B, T_MAIN = 8, 4, 4
NI_MARGIN = 1.10
CODES = {(1024, 512): dict(design=2.0, data="frozen", val3_seed=[41002, 1024, 3]),
         (512, 256): dict(design=2.0, data="sim", val3_seed=[51002, 512, 256, 3]),
         (1024, 768): dict(design=3.0, data="sim", val3_seed=[51002, 1024, 768, 3]),      # phụ lục đề cương
         (1024, 256): dict(design=1.5, data="sim", val3_seed=[51002, 1024, 256, 3])}


def snrs_of(N, K):
    """bốn điểm SNR của một mã: điểm thiết kế − 0,5; +0; +0,5; +1,0 dB."""
    d = CODES[(N, K)]["design"]; return tuple(d + x for x in (-0.5, 0.0, 0.5, 1.0))


def scl_path(N, K, s, seed0, tag="20261129"):
    return OUT / (f"scl_N{N}_K{K}_L2_snr{s:g}_seed{seed0}_{tag}".replace(".", "p") + ".npz")
CFG = {"A": dict(code=(1024, 512), seed=lambda i: [91001, 1024, i], frames=(30000, 150000, 200000, 400000),
                 scl={2.0: RS / "scl_N1024_K512_L2_snr2_20261128.npz", 2.5: RS / "scl_N1024_K512_L2_snr2p5_20261128b.npz",
                      3.0: RS / "scl_N1024_K512_L2_snr3_20261128b.npz", 1.5: RS / "scl_N1024_K512_L2_snr1p5_20261128.npz"},
                 role="stage 1: test stream 91001 of EXP-021/022 (exploratory for every gate other than G7)"),
       "B": dict(code=(1024, 512), seed=lambda i: [93001, 1024, 512, i], frames=(30000, 150000, 200000, 800000),
                 scl={s: scl_path(1024, 512, s, 93001) for s in (2.0, 2.5, 3.0)},
                 role="stage 2: NEW stream 93001 (confirmatory)"),
       "C": dict(code=(512, 256), seed=lambda i: [91001, 512, 256, i], frames=(30000, 100000, 150000, 300000),
                 scl={s: scl_path(512, 256, s, 91001) for s in (2.0, 2.5, 3.0)},
                 role="stage 3: second code, its EXP-021 test stream (confirmatory for G7 and H*)"),
       "D": dict(code=(1024, 768), seed=lambda i: [91001, 1024, 768, i], frames=(30000, 100000, 150000, 300000),
                 scl={s: scl_path(1024, 768, s, 91001) for s in (3.5, 4.0)}, role="stage 4 (protocol addendum): third code, its EXP-021 test stream"),
       "E": dict(code=(1024, 256), seed=lambda i: [91001, 1024, 256, i], frames=(30000, 100000, 150000, 300000),
                 scl={s: scl_path(1024, 256, s, 91001) for s in (2.0, 2.5)}, role="stage 5 (protocol addendum): fourth code, its EXP-021 test stream")}
ADDENDUM = OUT / "PROTOCOL_EXP023_ADDENDUM_20261129.md"; ADDENDUM2 = OUT / "PROTOCOL_EXP023_ADDENDUM2_20261129.md"


def proto_hash():
    return hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()


def gate_ops(cols, N, K, kind="logistic"):
    """số phép của phần thống kê + tích vô hướng (logistic) hoặc + 1 phép so (ngưỡng); cùng công thức với cost_full_scope."""
    c = set(cols); g = len(cols) if kind == "logistic" else 1
    g += (K - 1) * (0 in c) + (K - 1) * (1 in c) + (2 * K + 1) * (2 in c) + K * len(c & {3, 4, 5})
    g += (topm(K, K // 2 + 1) + 4) * bool(c & {6, 7, 8, 9}) + (N - 1) * (10 in c) + (N - 1) * (11 in c)
    return g


assert gate_ops(LOGI["G12"], 1024, 512) == 8460 and gate_ops(LOGI["G7"], 1024, 512) == 4611


def S_of(N):
    return N * int(math.log2(N))


def P_act(K, T):
    return (3 * K - 1) + topm(K, T) + T


def cf(N, K, ops, a, T):
    S = S_of(N); return (1 + a * T) * (1 + N / S) + (ops + a * P_act(K, T)) / S


def a_for_cf(N, K, ops, target, T):
    S = S_of(N); return (target - (1 + N / S) - ops / S) / (T * (1 + N / S) + P_act(K, T) / S)


def cm(N, K, n_mac, a, T):
    return 1 + a * T + (n_mac + a * K) / S_of(N)


# ---------------------------------------------------------------- dữ liệu huấn luyện / kiểm định
def simulate(N, K, design, snr, frames, seed, keep_all=False):
    info, frozen, _ = construct_ga(N, K, design, K / N); dec = SCDecoder(N, frozen); rng = np.random.default_rng(seed); sig = ebn0_to_sigma(snr, K / N)
    X, y, A, F = [], [], [], []; done = 0; bs = 1000 if keep_all else 2000
    while done < frames:
        B = min(bs, frames - done); bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), sig, rng); u, d = dec.decode(llr)
        e = u[:, info] != bits; w = e.any(axis=1); a = np.abs(d[:, info])
        X.append(det_features(a, np.abs(llr))); y.append(w); A.append(a[w].astype(np.float32)); F.append(np.argmax(e[w], axis=1)); done += B
    return np.concatenate(X), np.concatenate(y), np.concatenate(A), np.concatenate(F)


def load_data(N, K):
    """Trả về (train: X, y, w), và val theo SNR: {s: (X, y(bool), w, A_err, F_err)} — val gồm cả luồng kiểm định 3,0 dB."""
    c = CODES[(N, K)]; val = {}; S4 = snrs_of(N, K)
    if c["data"] == "frozen":
        from src.utils.sc_error_dataset import load_split
        Xt, yt, wt = [], [], []
        for s in S4[:3]:
            d = load_split(DS, N, K, s, "train"); Xt.append(d.features); yt.append(d.frame_error.astype(float)); wt.append(d.sample_weight)
            v = load_split(DS, N, K, s, "val"); m = v.frame_error == 1
            val[s] = (v.features, m, v.sample_weight.astype(float), v.dec_llr_abs_info[m].astype(np.float32), np.argmax(v.error_vector[m], axis=1))
        tr = (np.concatenate(Xt), np.concatenate(yt), np.concatenate(wt))
    else:
        TR, VA = (8400, 17500, 35000), (1800, 3750, 7500); Xt, yt = [], []
        for i, s in enumerate(S4[:3]):
            X, y, _, _ = simulate(N, K, c["design"], s, TR[i], [51001, N, K, i]); Xt.append(X); yt.append(y.astype(float))
            X, y, A, F = simulate(N, K, c["design"], s, VA[i], [51002, N, K, i]); val[s] = (X, y, np.ones(len(y)), A, F)
        tr = (np.concatenate(Xt), np.concatenate(yt), np.ones(sum(len(v) for v in yt)))
    X, y, A, F = simulate(N, K, c["design"], S4[3], 120000, c["val3_seed"], keep_all=True); val[S4[3]] = (X, y, np.ones(len(y)), A, F)
    return tr, val


# ---------------------------------------------------------------- cổng
class Gate:
    def __init__(self, name, kind, cols, N, K, det=None, pa=None, pb=None, thr=None):
        self.name, self.kind, self.cols, self.det, self.pa, self.pb, self.thr = name, kind, cols, det, pa, pb, thr
        self.ops = gate_ops(cols, N, K, kind); self.n_mac = len(cols) if kind == "logistic" else 0

    def score(self, X):
        if self.kind == "logistic":
            return _sigmoid(self.pa * self.det.logits(X[:, self.cols]) + self.pb)
        return HDIR[self.cols[0]] * X[:, self.cols[0]].astype(np.float64)

    def act(self, X):
        return self.score(X) > self.thr


def design_threshold(score, y, w, logistic):
    """ngưỡng có tỉ lệ kích hoạt (có trọng số) nhỏ nhất còn giữ ≥ 99 % khung lỗi — đúng quy tắc platt_eta của EXP-022."""
    best = None
    for t in (np.unique(np.round(score, 6)) if logistic else np.concatenate([[-1e30], np.unique(score)])):   # -1e30: kích hoạt mọi khung
        act = score > t; rec = w[act & y].sum() / w[y].sum()
        if rec >= 0.99:
            c = (float(w[act].sum() / w.sum()), float(t)); best = c if best is None or c < best else best
    act = score > best[1]
    return best[1], best[0], float(w[act & y].sum() / w[y].sum())


def wquantile_thr(score, w, cap):
    """ngưỡng lỏng τ sao cho tỉ lệ kích hoạt có trọng số của {score > τ} xấp xỉ cap (cap ≥ 0,9 → mọi khung)."""
    if cap >= 0.9:
        return -1e30
    o = np.argsort(-score); cw = np.cumsum(w[o]) / w.sum(); k = min(int(np.searchsorted(cw, cap)), len(o) - 1)
    return float(score[o][k])


def mpath(N, K):
    return OUT / "models" / f"N{N}_K{K}"


def prepare(N, K, tag):
    t0 = time.perf_counter(); M = mpath(N, K); M.mkdir(parents=True, exist_ok=True); cfg = load_config(N, K); SNRS = snrs_of(N, K)
    (Xtr, ytr, wtr), val = load_data(N, K); pos_w = float(np.sum(wtr[ytr == 0]) / np.sum(wtr[ytr == 1]))
    Xv = np.concatenate([val[s][0] for s in SNRS[:3]]); yv = np.concatenate([val[s][1] for s in SNRS[:3]]).astype(bool); wv = np.concatenate([val[s][2] for s in SNRS[:3]])
    gates, rep = {}, {}
    for name, cols in LOGI.items():
        if name == "G12":
            det, pa, pb = cfg["det"], cfg["pa"], cfg["pb"]
        else:
            det = LogisticDetector(len(cols), seed=42); det.fit(Xtr[:, cols], ytr, wtr, pos_w, seed=42, epochs=300, lr=0.05, batch=8192)
            det.save(M / f"{name}.npz", extra=dict(N=N, K=K, columns=cols)); pa, pb = fit_platt(det.logits(Xv[:, cols]), yv.astype(float), wv)
        g = Gate(name, "logistic", cols, N, K, det, float(pa), float(pb)); thr, act, rec = design_threshold(g.score(Xv), yv, wv, True)
        g.thr = cfg["eta"] if name == "G12" else thr; gates[name] = g
        rep[name] = dict(kind="logistic", columns=cols, features=[FEAT[c] for c in cols], platt_a=g.pa, platt_b=g.pb, thr=g.thr, rule_thr=thr, val_activation=act, val_recall=rec)
    for j in HDIR:
        g = Gate("H_" + FEAT[j], "threshold", [j], N, K); thr, act, rec = design_threshold(g.score(Xv), yv, wv, False); g.thr = thr; gates[g.name] = g
        rep[g.name] = dict(kind="threshold", columns=[j], features=[FEAT[j]], direction="below" if HDIR[j] < 0 else "above", thr=thr, statistic_threshold=HDIR[j] * thr,
                           val_activation=act, val_recall=rec)
    hstar = min((n for n in gates if n.startswith("H_")), key=lambda n: rep[n]["val_activation"])
    # kiểm tái lập
    chk = dict(G12_rule_thr_minus_stored_eta=rep["G12"]["rule_thr"] - cfg["eta"])
    if (N, K) == (1024, 512):
        for n in ("G7", "G5", "G3"):
            j = json.loads((ROOT / "results" / "gate_study" / "models" / f"{n}.json").read_text(encoding="utf-8"))
            chk[f"{n}_vs_EXP022"] = dict(eta=rep[n]["thr"] - j["eta"], platt_a=rep[n]["platt_a"] - j["platt_a"], platt_b=rep[n]["platt_b"] - j["platt_b"])
            assert abs(chk[f"{n}_vs_EXP022"]["eta"]) < 1e-12, chk
    else:
        det = LogisticDetector(12, seed=42); det.fit(Xtr, ytr, wtr, pos_w, seed=42); pa, pb = fit_platt(det.logits(Xv), yv.astype(float), wv)
        g = Gate("G12r", "logistic", list(range(12)), N, K, det, float(pa), float(pb)); thr, act, rec = design_threshold(g.score(Xv), yv, wv, True)
        chk["G12_retrained_vs_EXP021"] = dict(eta=thr - cfg["eta"], platt_a=float(pa) - cfg["pa"], platt_b=float(pb) - cfg["pb"])
        assert abs(thr - cfg["eta"]) < 1e-9, chk
    T = T_MAIN; persnr, tabs, perm = {}, {}, {}
    for n, g in gates.items():
        rep[n].update(gate_ops=g.ops, gate_cost_sc=g.ops / S_of(N)); persnr[n], tabs[n] = {}, {}
        for s in SNRS:
            X, y, w, A, F = val[s]; a = g.act(X); y = y.astype(bool)
            persnr[n][f"{s:g}"] = dict(activation=float(w[a].sum() / w.sum()), recall=float(w[a & y].sum() / w[y].sum()), error_frames=int(y.sum()), frames=int(len(y)))
            keep = a[y]; best, tab = pick_alpha(A[keep], F[keep])
            tabs[n][f"{s:g}"] = dict(gated_error_frames=int(keep.sum()), best_alpha=best, mean_coverage={str(k): v for k, v in tab.items()})
        rep[n]["val_by_snr"] = persnr[n]
    for s in SNRS:                                        # tập phủ: ngưỡng lỏng cho G7 và H* (đặt trên kiểm định tại từng SNR)
        X, y, w, _, _ = val[s]; a7 = persnr["G7"][f"{s:g}"]["activation"]; aH = persnr[hstar][f"{s:g}"]["activation"]
        a_eq = a_for_cf(N, K, gates[hstar].ops, cf(N, K, gates["G7"].ops, a7, T), T); cap = min(1.0, 1.6 * max(a_eq, a7, aH) + 0.03)
        perm[f"{s:g}"] = dict(cap=cap, predicted_equal_cost_activation=a_eq, G7=wquantile_thr(gates["G7"].score(X), w, cap), Hstar=wquantile_thr(gates[hstar].score(X), w, cap))
    out = dict(purpose="EXP-023 prepare: learned and non-learned gates, design thresholds, alpha-by-SNR, permissive thresholds (validation only)", tag=tag, N=N, K=K,
               design_ebn0_db=CODES[(N, K)]["design"], protocol_sha256=proto_hash(), gates=rep, hstar=hstar, alpha_by_snr=tabs, permissive=perm, reproduction=chk,
               grid=list(ALPHA_GRID), val3=dict(seed=CODES[(N, K)]["val3_seed"], frames=120000, sc_errors=int(val[SNRS[3]][1].sum()), snr=SNRS[3]), snrs=list(SNRS),
               env=dict(python=platform.python_version(), numpy=np.__version__), elapsed_s=round(time.perf_counter() - t0, 1))
    (OUT / f"prepare_N{N}_K{K}_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n in gates:
        r = rep[n]; print(f"{n:10s} {r['kind']:9s} ops {r['gate_ops']:5d} = {r['gate_cost_sc']:.3f} SC | val: a {r['val_activation']:.4f} recall {r['val_recall']:.4f} | "
                          + " ".join(f"{s}:{v['activation']:.3f}/{v['recall']:.3f}" for s, v in persnr[n].items()) + " | α " + "/".join(str(tabs[n][f'{s:g}']['best_alpha']) for s in SNRS))
    print(f"H* = {hstar}; kiểm tái lập: {chk}\ntập phủ: {perm}\n# saved prepare_N{N}_K{K}_{tag}.json [{time.perf_counter() - t0:.0f}s]")


def load_gates(N, K, tag):
    prep = json.loads((OUT / f"prepare_N{N}_K{K}_{tag}.json").read_text(encoding="utf-8")); cfg = load_config(N, K); g = {}
    for n in list(LOGI) + [prep["hstar"]]:
        r = prep["gates"][n]
        if r["kind"] == "logistic":
            det = cfg["det"] if n == "G12" else LogisticDetector.load(mpath(N, K) / f"{n}.npz")[0]
            g[n] = Gate(n, "logistic", r["columns"], N, K, det, r["platt_a"], r["platt_b"], r["thr"])
        else:
            g[n] = Gate(n, "threshold", r["columns"], N, K, thr=r["thr"])
    return prep, g


def prepare2(N, K, tag):
    """Phụ lục 2: ngưỡng theo SNR cho G7 và H* — quy tắc 99 % áp dụng trên tập kiểm định CỦA TỪNG SNR (không dùng luồng thử)."""
    prep, gates = load_gates(N, K, tag); _, val = load_data(N, K); hs = prep["hstar"]; out = {}
    for s in snrs_of(N, K):
        X, y, w, _, _ = val[s]; y = y.astype(bool); out[f"{s:g}"] = {}
        for label, g in (("G7", gates["G7"]), ("Hstar", gates[hs])):
            thr, act, rec = design_threshold(g.score(X), y, w, g.kind == "logistic"); pt = prep["permissive"][f"{s:g}"][label]
            out[f"{s:g}"][label] = dict(thr=thr, val_activation=act, val_recall=rec, val_error_frames=int(y.sum()), val_frames=int(len(y)), pooled_design_thr=g.thr,
                                        permissive_thr=pt, inside_superset=bool(thr >= pt))
        print(f"{s} dB: " + "; ".join(f"{k}: thr {v['thr']:.6g} (gộp {v['pooled_design_thr']:.6g}) a_val {v['val_activation']:.4f} rec {v['val_recall']:.4f} trong tập phủ: {v['inside_superset']}"
                                      for k, v in out[f"{s:g}"].items()))
    (OUT / f"thresholds_by_snr_N{N}_K{K}_{tag}.json").write_text(json.dumps(dict(purpose="EXP-023 addendum 2: SNR-indexed gate thresholds (per-SNR validation rule)",
        N=N, K=K, hstar=hs, rule="smallest activation keeping >= 99 % of the validation error frames AT THAT SNR", addendum2_sha256=hashlib.sha256(ADDENDUM2.read_bytes()).hexdigest(),
        thresholds=out), indent=1), encoding="utf-8")
    print(f"# saved thresholds_by_snr_N{N}_K{K}_{tag}.json")


# ---------------------------------------------------------------- chạy trên luồng thử
def run(key, snr, tag, max_frames=None):
    c = CFG[key]; N, K = c["code"]; design = CODES[(N, K)]["design"]; idx = snrs_of(N, K).index(snr); n_frames = min(c["frames"][idx], max_frames or 10 ** 9)
    prep, gates = load_gates(N, K, tag); gn = list(gates); hs = prep["hstar"]; pm_ = prep["permissive"][f"{snr:g}"]
    alphas = sorted({prep["alpha_by_snr"][g][f"{snr:g}"]["best_alpha"] for g in gn})
    info, frozen, _ = construct_ga(N, K, design, K / N); dec = SCDecoder(N, frozen); sig = ebn0_to_sigma(snr, K / N)
    rng = np.random.default_rng(c["seed"](idx)); done = 0; t0 = time.perf_counter(); dev = 0.0; viol = 0
    Wr, Ac, SI, SC7, SCH, TA, G1, OB = [], [], [], [], [], [], [], []; WM = {a: [] for a in alphas}; IL = {a: [] for a in alphas}
    while done < n_frames:
        B = min(1000, n_frames - done); bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), sig, rng); u0, d0 = dec.decode(llr)
        e0 = u0[:, info] != bits; wrong = e0.any(axis=1); a_dec = np.abs(d0[:, info]); X = det_features(a_dec, np.abs(llr))
        act = np.stack([gates[g].act(X) for g in gn], axis=1); s7 = gates["G7"].score(X); sH = gates[hs].score(X)
        tierA = act.any(axis=1); sup = tierA | (s7 > pm_["G7"]) | (sH > pm_["Hstar"]); U = np.where(sup)[0]; nU = U.size
        g1 = np.zeros(nU, bool); ob = np.zeros(nU, bool); wm = {a: np.repeat(wrong[U][:, None], T_A, axis=1) for a in alphas}; il = {a: np.zeros((nU, T_A), bool) for a in alphas}
        if nU:
            wu = wrong[U]; fe = np.where(wu, np.argmax(e0[U], axis=1), -1); iw = np.where(wu)[0]
            l64 = llr[U].astype(np.float64); mt = channel_metric(bits[U], info, N, l64); m0 = channel_metric(u0[U][:, info], info, N, l64)
            if iw.size:
                ug, _ = dec.decode(llr[U][iw], flip_pos=info[fe[iw]]); gg = np.zeros(nU, bool); gg[iw] = ~np.any(ug[:, info] != bits[U][iw], axis=1)
                g1 = gg; ob = wu & gg & (m0 < mt - TOL)
            for Tm, rows in ((T_A, np.where(tierA[U])[0]), (T_B, np.where(~tierA[U])[0])):       # tầng A tới T = 8, tầng B tới T = 4
                if not rows.size:
                    continue
                R = U[rows]; lu, bu, wr_ = llr[R], bits[R], wrong[R]; pm0 = sequence_path_metric(u0[R], d0[R])
                for a in alphas:
                    seq = dscf_order(a_dec[R], a)[:, :Tm]; pms, mcs, outs = [pm0], [m0[rows]], [u0[R][:, info]]
                    for t in range(Tm):
                        ut, dt = dec.decode(lu, flip_pos=info[seq[:, t]]); pms.append(sequence_path_metric(ut, dt))
                        mcs.append(channel_metric(ut[:, info], info, N, l64[rows])); outs.append(ut[:, info])
                    PM = np.stack(pms, axis=1); MC = np.stack(mcs, axis=1); dev = max(dev, float(np.abs((PM - PM[:, :1]) - (MC - MC[:, :1])).max()))
                    hit = seq == fe[rows][:, None]; pos = np.where(hit.any(axis=1), np.argmax(hit, axis=1), 10 ** 6)
                    for T in range(1, T_A + 1):
                        Te = min(T, Tm); sel = np.argmin(PM[:, :1 + Te], axis=1); o = outs[0].copy()
                        for j in range(1, 1 + Te):
                            pk = sel == j
                            if pk.any():
                                o[pk] = outs[j][pk]
                        nw = np.any(o != bu, axis=1); wm[a][rows, T - 1] = nw; il[a][rows, T - 1] = pos < Te
                        if T <= Tm:
                            viol += int((nw & ~wr_ & ~(np.take_along_axis(MC, sel[:, None], axis=1)[:, 0] < mt[rows] - TOL)).sum())
        Wr.append(wrong); Ac.append(act); SI.append((U + done).astype(np.int64)); SC7.append(s7[U].astype(np.float64)); SCH.append(sH[U].astype(np.float64))
        TA.append(tierA[U]); G1.append(g1); OB.append(ob)
        for a in alphas:
            WM[a].append(wm[a]); IL[a].append(il[a])
        done += B
        if (done // 1000) % 50 == 0 or done >= n_frames:
            print(f"  {key} {snr} dB {done}/{n_frames} [{time.perf_counter() - t0:.0f}s] SC {np.concatenate(Wr).mean():.5f} phủ {sum(len(x) for x in SI) / done:.3f} act "
                  + " ".join(f"{g}:{np.concatenate(Ac)[:, i].mean():.4f}" for i, g in enumerate(gn)), flush=True)
    d = dict(frames=np.int64(n_frames), wrong=np.packbits(np.concatenate(Wr)), act=np.packbits(np.concatenate(Ac), axis=0), gates=np.array(gn), hstar=np.array(hs),
             sup_idx=np.concatenate(SI), score_G7=np.concatenate(SC7), score_H=np.concatenate(SCH), tierA=np.packbits(np.concatenate(TA)),
             g1=np.packbits(np.concatenate(G1)), ob=np.packbits(np.concatenate(OB)), alphas=np.array(alphas), elapsed=time.perf_counter() - t0, pm_dev=dev, harm_viol=viol,
             seed=np.array(c["seed"](idx)), protocol_sha256=np.array(proto_hash()))
    for a in alphas:
        d[f"wm_{a:g}"] = np.packbits(np.concatenate(WM[a]), axis=0); d[f"il_{a:g}"] = np.packbits(np.concatenate(IL[a]), axis=0)
    np.savez_compressed(str(OUT / f"frames_{key}_snr{snr:g}_{tag}".replace(".", "p")) + ".npz", **d)
    print(f"# saved frames {key} snr {snr} ({time.perf_counter() - t0:.0f}s) alphas {alphas} pm_dev {dev:.2e} harm_viol {viol}")


# ---------------------------------------------------------------- thống kê
def mcn(wa, wb):
    n01 = int((~wa & wb).sum()); n10 = int((wa & ~wb).sum()); n11 = int((wa & wb).sum()); n = wa.size
    d = wa.astype(np.float64) - wb; se = float(d.std(ddof=1) / math.sqrt(n)); m = float(d.mean())
    return dict(fe_a=int(wa.sum()), fe_b=int(wb.sum()), a_only=n10, b_only=n01, both=n11, p=float(mcnemar_exact(PairedBinaryCounts(n - n01 - n10 - n11, n01, n10, n11))),
                risk_diff=m, ci95=[m - 1.959964 * se, m + 1.959964 * se], rel=float(wa.sum() / max(wb.sum(), 1) - 1))


def rr_ni(q, n, margin=NI_MARGIN, boot=10000, seed=20261129):
    """tỉ số FER ghép cặp: khoảng 95 % trên thang log (phương sai (b+c)/((a+b)(a+c))), p một phía của H0: RR ≥ margin, bootstrap kiểm chéo."""
    a, b, c = q["both"], q["a_only"], q["b_only"]; na, nb = a + b, a + c
    if na == 0 or nb == 0:
        return dict(rr=None)
    rr = na / nb; se = math.sqrt((b + c) / (na * nb)) if b + c else 0.0; lo, hi = rr * math.exp(-1.959964 * se), rr * math.exp(1.959964 * se)
    p = float(norm.cdf((math.log(rr) - math.log(margin)) / se)) if se > 0 else (0.0 if rr < margin else 1.0)
    m = np.random.default_rng(seed).multinomial(n, [a / n, b / n, c / n, 1 - (a + b + c) / n], size=boot); rb = (m[:, 0] + m[:, 1]) / np.maximum(m[:, 0] + m[:, 2], 1)
    return dict(rr=rr, se_log=se, ci95=[lo, hi], p_noninferior=p, margin=margin, boot_ci95=[float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))])


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run_max = 0.0
    for r, i in enumerate(o):
        run_max = max(run_max, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run_max)
    return [float(x) for x in adj]


def analyse(key, tag):
    c = CFG[key]; N, K = c["code"]; prep, gates = load_gates(N, K, tag); hs = prep["hstar"]; S = S_of(N); scl_cf = scl_cost(N, K, 2)["C_f"]; SNRS = snrs_of(N, K)
    rows, curves, res = [], [], dict(tag=tag, cfg=key, role=c["role"], N=N, K=K, hstar=hs, protocol_sha256=proto_hash(),
                            addendum_sha256=hashlib.sha256(ADDENDUM.read_bytes()).hexdigest() if key in ("D", "E") else None,
                            addendum2_sha256=hashlib.sha256(ADDENDUM2.read_bytes()).hexdigest(), scl2_C_f=scl_cf, ni_margin=NI_MARGIN, points={})
    fam = {"Q1_equal_cost": [], "Q1_equal_activation": [], "Q2_noninferiority": [], "G7_vs_G12": [], "Hstar_vs_G7_design": [], "Q4_snr_threshold": []}
    tbf = OUT / f"thresholds_by_snr_N{N}_K{K}_{tag}.json"; tbs = json.loads(tbf.read_text(encoding="utf-8"))["thresholds"] if tbf.exists() else {}
    for si, s in enumerate(SNRS):
        f = pathlib.Path(str(OUT / f"frames_{key}_snr{s:g}_{tag}".replace(".", "p")) + ".npz")
        if not f.exists():
            continue
        z = np.load(f); assert str(z["protocol_sha256"]) == proto_hash(); n = int(z["frames"]); gn = [str(x) for x in z["gates"]]
        wrong = np.unpackbits(z["wrong"])[:n].astype(bool); act = np.unpackbits(z["act"], axis=0)[:n].astype(bool); sidx = z["sup_idx"]; m = sidx.size
        tierA = np.unpackbits(z["tierA"])[:m].astype(bool); g1s = np.unpackbits(z["g1"])[:m].astype(bool); obs = np.unpackbits(z["ob"])[:m].astype(bool)
        alphas = [float(a) for a in z["alphas"]]; score = {"G7": z["score_G7"], hs: z["score_H"]}
        wmf, ilf = {}, {}
        for a in alphas:                                                   # trải về độ dài n (ngoài tập phủ: không giải lại)
            w_ = np.repeat(wrong[:, None], T_A, axis=1); w_[sidx] = np.unpackbits(z[f"wm_{a:g}"], axis=0)[:m].astype(bool); wmf[a] = w_
            i_ = np.zeros((n, T_A), bool); i_[sidx] = np.unpackbits(z[f"il_{a:g}"], axis=0)[:m].astype(bool); ilf[a] = i_
        g1 = np.zeros(n, bool); g1[sidx] = g1s; ob = np.zeros(n, bool); ob[sidx] = obs; inA = np.zeros(n, bool); inA[sidx] = tierA; insup = np.zeros(n, bool); insup[sidx] = True
        al = {g: prep["alpha_by_snr"][g][f"{s:g}"]["best_alpha"] for g in gn}
        assert all(inA[act[:, i]].all() for i in range(len(gn)))
        out = lambda g, T: np.where(act[:, gn.index(g)], wmf[al[g]][:, T - 1], wrong)

        def top(g, k, T):                                                  # k khung có điểm cao nhất của cổng g (ngưỡng đặt lại theo tỉ lệ kích hoạt)
            assert T <= T_B; perm_thr = prep["permissive"][f"{s:g}"]["G7" if g == "G7" else "Hstar"]
            ok = score[g] > perm_thr; assert k <= int(ok.sum()), (s, g, k, int(ok.sum()))
            o = np.lexsort((sidx, -score[g])); pick = o[:k]; assert ok[pick].all()
            a_ = np.zeros(n, bool); a_[sidx[pick]] = True
            return a_, np.where(a_, wmf[al[g]][:, T - 1], wrong)

        pt = dict(frames=n, sc_errors=int(wrong.sum()), superset=m / n, alphas=al, pm_dev=float(z["pm_dev"]), harm_viol=int(z["harm_viol"]), seed=[int(x) for x in z["seed"]],
                  elapsed_s=float(z["elapsed"]), gates={}, pairs={})
        for g in gn:
            ag = act[:, gn.index(g)]; a_rate = float(ag.mean()); miss = int((wrong & ~ag).sum())
            pt["gates"][g] = dict(activation=a_rate, miss=miss, recall=1 - miss / int(wrong.sum()), precision=float((wrong & ag).sum() / max(ag.sum(), 1)), alpha_snr=al[g],
                                  gate_cost_sc=gates[g].ops / S)
            for T in range(1, T_A + 1):
                w = out(g, T); multi = wrong & ag & ~g1; ml0 = wrong & ag & g1 & ob; ok1 = wrong & ag & g1 & ~ob
                rank = ok1 & ~ilf[al[g]][:, T - 1]; pmc = ok1 & ilf[al[g]][:, T - 1] & w; harm = ~wrong & ag & w; fe = int(w.sum())
                assert fe == miss + int(multi.sum() + ml0.sum() + rank.sum() + pmc.sum() + harm.sum()), (s, g, T)
                lo, hi = cp_ci(fe, n)
                rows.append(dict(cfg=key, N=N, K=K, snr=s, gate=g, kind=gates[g].kind, alpha=al[g], T=T, frames=n, frame_errors_sc=int(wrong.sum()), activation_rate=a_rate,
                                 recall=1 - miss / int(wrong.sum()), fe_end=fe, fer_end=fe / n, fer_lo=lo, fer_hi=hi, err_miss=miss, err_multi=int(multi.sum()),
                                 err_ml0=int(ml0.sum()), err_rank=int(rank.sum()), err_pm=int(pmc.sum()), err_harm=int(harm.sum()),
                                 C_m=cm(N, K, gates[g].n_mac, a_rate, T), C_f=cf(N, K, gates[g].ops, a_rate, T), gate_cost_sc=gates[g].ops / S))
        P_ = pt["pairs"]; T = T_MAIN
        # --- Q1: H* đặt lại ngưỡng để CÙNG C_f với G7 thiết kế; và cùng tỉ lệ kích hoạt
        a7 = pt["gates"]["G7"]["activation"]; c7 = cf(N, K, gates["G7"].ops, a7, T); k_eq = int(round(n * a_for_cf(N, K, gates[hs].ops, c7, T))); k_eq = max(min(k_eq, n), 0)
        nsup_H = int((score[hs] > prep["permissive"][f"{s:g}"]["Hstar"]).sum())
        if k_eq <= nsup_H:
            aH, wH = top(hs, k_eq, T); q = mcn(wH, out("G7", T))
            q.update(matched="equal C_f", k=k_eq, activation_H=k_eq / n, recall_H=float(1 - (wrong & ~aH).sum() / wrong.sum()), C_f_H=cf(N, K, gates[hs].ops, k_eq / n, T), C_f_G7=c7)
            P_["Q1|equal_cost|Hstar_vs_G7|T4"] = q; fam["Q1_equal_cost"].append((s, q["p"]))
        else:
            P_["Q1|equal_cost|Hstar_vs_G7|T4"] = dict(matched="equal C_f", note="matched activation outside the stored superset", k=k_eq, superset_H=nsup_H)
        k7 = int(act[:, gn.index("G7")].sum()); aH, wH = top(hs, k7, T); q = mcn(wH, out("G7", T))
        q.update(matched="equal activation", k=k7, recall_H=float(1 - (wrong & ~aH).sum() / wrong.sum()), recall_G7=pt["gates"]["G7"]["recall"],
                 C_f_H=cf(N, K, gates[hs].ops, k7 / n, T), C_f_G7=c7); P_["Q1|equal_activation|Hstar_vs_G7|T4"] = q; fam["Q1_equal_activation"].append((s, q["p"]))
        kH = int(act[:, gn.index(hs)].sum())
        if kH <= int((score["G7"] > prep["permissive"][f"{s:g}"]["G7"]).sum()):   # chiều ngược: G7 đặt lại ngưỡng về tỉ lệ kích hoạt của H* thiết kế
            a7m, w7m = top("G7", kH, T); q = mcn(w7m, out(hs, T)); q.update(matched="equal activation (G7 re-thresholded to H* design activation)", k=kH,
                recall_G7=float(1 - (wrong & ~a7m).sum() / wrong.sum()), recall_H=pt["gates"][hs]["recall"]); P_["Q1|equal_activation_reverse|G7_vs_Hstar|T4"] = q
        q = mcn(out(hs, T), out("G7", T)); q.update(C_f_H=cf(N, K, gates[hs].ops, pt["gates"][hs]["activation"], T), C_f_G7=c7); P_["design|Hstar_vs_G7|T4"] = q; fam["Hstar_vs_G7_design"].append((s, q["p"]))
        q = mcn(out("G7", T), out("G12", T)); P_["design|G7_vs_G12|T4"] = q; fam["G7_vs_G12"].append((s, q["p"]))
        for g in ("G5", "G3"):
            P_[f"design|{g}_vs_G7|T4"] = mcn(out(g, T), out("G7", T))
        # --- đường cong vận hành (mô tả): G7 và H* theo tỉ lệ kích hoạt, T = 4
        for g in ("G7", hs):
            nmax = int((score[g] > prep["permissive"][f"{s:g}"]["G7" if g == "G7" else "Hstar"]).sum())
            for fr in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0):
                k = int(round(fr * k7))
                if 0 < k <= nmax:
                    a_, w_ = top(g, k, T); curves.append(dict(cfg=key, snr=s, gate=g, T=T, activation=k / n, recall=float(1 - (wrong & ~a_).sum() / wrong.sum()), fe=int(w_.sum()),
                                                              fer=float(w_.mean()), C_f=cf(N, K, gates[g].ops, k / n, T), rel_to_G7_design_activation=fr))
        # --- Q2: so với SCL-2 trên cùng khung
        sf = c["scl"].get(s)
        if sf is not None and pathlib.Path(sf).exists():
            zz = np.load(sf); ns = int(zz["frames"]); assert ns >= n, (ns, n); ns = n; ws = np.unpackbits(zz["wrong"])[:ns].astype(bool)   # ns > n chỉ khi chạy thử --max-frames
            pt["scl2"] = dict(frames=ns, fe=int(ws.sum()), fer=float(ws.mean()), C_f=scl_cf, file=pathlib.Path(sf).name)
            for g in ("G7", hs, "G12"):
                for T2 in (1, 2, 4, 8):
                    q = mcn(out(g, T2), ws); q.update(rr_ni(q, n)); cg = cf(N, K, gates[g].ops, pt["gates"][g]["activation"], T2); q.update(C_f_gated=cg, cf_ratio=cg / scl_cf)
                    P_[f"Q2|{g}|T{T2}|SCL2"] = q
                if g in ("G7", hs) and s in SNRS[2:]:                       # hai điểm SNR cao nhất của mã
                    fam["Q2_noninferiority"].append((f"{s:g}|{g}", P_[f"Q2|{g}|T4|SCL2"]["p_noninferior"]))
        # --- Q4 (phụ lục 2): ngưỡng theo SNR đặt trên kiểm định của từng SNR
        if f"{s:g}" in tbs:
            pt["snr_threshold"] = {}
            for label, g in (("Hstar", hs), ("G7", "G7")):
                tb = tbs[f"{s:g}"][label]
                if not tb["inside_superset"]:
                    pt["snr_threshold"][g] = dict(note="not computable: threshold outside the stored superset", val_activation=tb["val_activation"]); continue
                a_ = np.zeros(n, bool); a_[sidx[score[g] > tb["thr"]]] = True; w_ = np.where(a_, wmf[al[g]][:, T - 1], wrong); ar = float(a_.mean())
                r_ = dict(thr=tb["thr"], activation=ar, recall=float(1 - (wrong & ~a_).sum() / wrong.sum()), fe=int(w_.sum()), C_f=cf(N, K, gates[g].ops, ar, T),
                          vs_pooled_design=mcn(w_, out(g, T)), C_f_pooled_design=cf(N, K, gates[g].ops, pt["gates"][g]["activation"], T))
                if "scl2" in pt:
                    q = mcn(w_, ws); q.update(rr_ni(q, n)); q.update(C_f_gated=r_["C_f"], cf_ratio=r_["C_f"] / scl_cf); r_["vs_scl2"] = q
                    if g == hs and s in SNRS[2:]:
                        fam["Q4_snr_threshold"] += [(f"{s:g}|noninferior", q["p_noninferior"]), (f"{s:g}|superior", q["p"])]
                pt["snr_threshold"][g] = r_
        res["points"][f"{s:g}"] = pt
    for k, v in fam.items():
        if v:
            adj = holm([p for _, p in v]); res[f"holm_{k}"] = {str(t if isinstance(t, str) else f"{t:g}"): dict(p=p, p_holm=a) for (t, p), a in zip(v, adj)}
    # --- kiểm tái lập
    rc = {}
    if key == "A":                                                         # từng khung so với EXP-022 (gate_study)
        for s in SNRS:
            fo = pathlib.Path(str(ROOT / "results" / "gate_study" / f"frames_snr{s:g}_20261128".replace(".", "p")) + ".npz")
            fnw = pathlib.Path(str(OUT / f"frames_A_snr{s:g}_{tag}".replace(".", "p")) + ".npz")
            if not (fo.exists() and fnw.exists()):
                continue
            zo = np.load(fo); zn = np.load(fnw); n = min(int(zo["frames"]), int(zn["frames"])); go = [str(x) for x in zo["gates"]]; gnw = [str(x) for x in zn["gates"]]
            wo = np.unpackbits(zo["wrong"])[:n].astype(bool); ao = np.unpackbits(zo["act"], axis=0)[:n].astype(bool)
            wn = np.unpackbits(zn["wrong"])[:n].astype(bool); an = np.unpackbits(zn["act"], axis=0)[:n].astype(bool); sidx = zn["sup_idx"]; diff = int((wo != wn).sum())
            for g in ("G12", "G7", "G5", "G3"):
                a = prep["alpha_by_snr"][g][f"{s:g}"]["best_alpha"]; diff += int((ao[:, go.index(g)] != an[:, gnw.index(g)]).sum())
                if f"wm_{a:g}" in zo.files:
                    wmo = np.unpackbits(zo[f"wm_{a:g}"], axis=0)[:n].astype(bool); wmn = np.repeat(wn[:, None], T_A, axis=1)
                    wmn[sidx] = np.unpackbits(zn[f"wm_{a:g}"], axis=0)[:sidx.size].astype(bool); ag = an[:, gnw.index(g)]
                    diff += int((np.where(ag[:, None], wmo, wo[:, None]) != np.where(ag[:, None], wmn, wn[:, None])).sum())
            rc[f"{s:g}"] = dict(per_frame_differences_vs_EXP022=diff, frames_compared=n)
    if key in ("C", "D", "E"):                                             # số khung SC sai và kích hoạt G12 so với CSV của EXP-021
        old = list(csv.DictReader(open(RS / f"N{N}_K{K}_20261128.csv", encoding="utf-8")))
        for s, pt in res["points"].items():
            o = next(r for r in old if abs(float(r["snr"]) - float(s)) < 1e-9)
            rc[s] = dict(sc_errors=(pt["sc_errors"], int(o["frame_errors_sc"])), activation_G12=(pt["gates"]["G12"]["activation"], float(o["activation_rate"])))
            assert pt["sc_errors"] == int(o["frame_errors_sc"]) and abs(pt["gates"]["G12"]["activation"] - float(o["activation_rate"])) < 1e-9, rc[s]
    res["reproduction"] = rc
    with open(OUT / f"gate_control_{key}_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(OUT / f"curves_{key}_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curves[0].keys())); w.writeheader(); w.writerows(curves)
    (OUT / f"analysis_{key}_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"# saved gate_control_{key}_{tag}.csv ({len(rows)} rows), curves ({len(curves)} rows), analysis_{key}_{tag}.json; tái lập: {rc}")
    for s, pt in res["points"].items():
        print(f"== {key} {s} dB: {pt['frames']} khung, SC {pt['sc_errors']}, phủ {pt['superset']:.3f}; " + "; ".join(f"{g}: a {v['activation']:.4f} rec {v['recall']:.4f}" for g, v in pt["gates"].items()))
        for k in ("Q1|equal_cost|Hstar_vs_G7|T4", "Q1|equal_activation|Hstar_vs_G7|T4", "design|Hstar_vs_G7|T4"):
            q = pt["pairs"].get(k, {})
            if "p" in q:
                print(f"     {k}: H* {q['fe_a']} vs G7 {q['fe_b']} ({q['a_only']}:{q['b_only']}) p={q['p']:.3g}  C_f {q.get('C_f_H', 0):.3f} vs {q.get('C_f_G7', 0):.3f}")
        for g, r_ in pt.get("snr_threshold", {}).items():
            if "fe" in r_:
                q = r_.get("vs_scl2"); print(f"     ngưỡng theo SNR {g}: a {r_['activation']:.4f} rec {r_['recall']:.4f} lỗi {r_['fe']} C_f {r_['C_f']:.3f}"
                                           + (f" | SCL-2 {q['fe_b']} ({q['a_only']}:{q['b_only']}) p={q['p']:.3g} RR {q['rr']:.3f} [{q['ci95'][0]:.3f}, {q['ci95'][1]:.3f}] p_NI {q['p_noninferior']:.2e}" if q else ""))
        for g in ("G7", hs):
            q = pt["pairs"].get(f"Q2|{g}|T4|SCL2")
            if q:
                print(f"     SCL-2 vs {g} T=4: {q['fe_a']} vs {q['fe_b']} ({q['a_only']}:{q['b_only']}) p={q['p']:.3g} RR {q['rr']:.3f} [{q['ci95'][0]:.3f}, {q['ci95'][1]:.3f}] "
                      f"p_NI {q['p_noninferior']:.2e} C_f {q['C_f_gated']:.3f} ({q['cf_ratio'] - 1:+.0%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("prepare", "prepare2", "run", "analyse")); ap.add_argument("--tag", required=True)
    ap.add_argument("--code", type=int, nargs=2); ap.add_argument("--cfg", choices=tuple(CFG)); ap.add_argument("--snr", type=float)
    ap.add_argument("--max-frames", type=int, default=None, dest="max_frames"); a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    {"prepare": lambda: prepare(a.code[0], a.code[1], a.tag), "prepare2": lambda: prepare2(a.code[0], a.code[1], a.tag), "run": lambda: run(a.cfg, a.snr, a.tag, a.max_frames), "analyse": lambda: analyse(a.cfg, a.tag)}[a.cmd]()

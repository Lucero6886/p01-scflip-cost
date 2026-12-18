#!/usr/bin/env python3
"""EXP-026 (ledger C-110): the flip ranker of P01 retrained SEPARATELY FOR EACH SNR, (1024, 512).

Question (protocol results/ranker_per_snr/PROTOCOL_EXP026_20261206.md, hashed before the first run): Fig. 4 of the manuscript compares the
DSCF rule with a per-SNR alpha (D_s) with ONE ranker trained on three pooled SNRs. Does the conclusion survive when the ranker is trained
per SNR as well, with at least as many labelled failures at each SNR as the pooled ranker had in total (4087)?

Design: gate = the frozen logistic gate of the paper (never retrained); architecture, candidate pool, features and training recipe
unchanged; new TRAINING streams [44001, N, K, run, snr_index]; test stream 91001, the frames of Table I. Three training runs per SNR.

The decoding and the bookkeeping are the code of scripts/review_checks.py (EXP-024), imported as a module with its output folder, model
folder, protocol file and replica list redirected, so that every re-decoding, error class and paired statistic is computed by the same
functions as in the manuscript. Nothing under results/review_checks/ is read for writing.

    python scripts/ranker_per_snr.py train --run 0 --snr-index 0 --tag 20261206      (run 0..2, snr-index 0..2 = 1.5, 2.0, 2.5 dB)
    python scripts/ranker_per_snr.py run --snr 1.5 --tag 20261206                    (then 2.0, 2.5)
    python scripts/ranker_per_snr.py analyse --tag 20261206
"""
import argparse, csv, hashlib, json, math, pathlib, platform, shutil, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_checks as rc                                      # noqa: E402  (puts code/, src/ and scripts/ on the path)
import numpy as np                                              # noqa: E402
from review_checks import (N, K, DESIGN, T_MAX, construct_ga, SCDecoder, ebn0_to_sigma, awgn_llr, encode, det_features, _sigmoid,   # noqa: E402
                           build_candidates_and_features_v2, label_in_candidates, load_config, tune_alpha_frozen, cu, cp_ci)

SRC = ROOT / "results" / "review_checks"                        # EXP-024, read only
OUT = ROOT / "results" / "ranker_per_snr"
rc.OUT = OUT; rc.MODELS = OUT / "models"; rc.PROTOCOL = OUT / "PROTOCOL_EXP026_20261206.md"
SNRS3 = (1.5, 2.0, 2.5); RUNS = (0, 1, 2); TARGET = 4087; TRAIN_SEED = 44001; BATCH = 2000
rep_id = lambda j, i: 10 * (j + 1) + (i + 1)                    # 11, 12, 13 = run 0 at 1.5, 2.0, 2.5 dB; 21.. = run 1; 31.. = run 2
rc.REPS = (0,) + tuple(rep_id(j, i) for j in RUNS for i in range(3))


def train(j, i, tag):
    t0 = time.perf_counter(); s = SNRS3[i]; rep = rep_id(j, i); out = rc.MODELS / f"rep{rep}"; out.mkdir(parents=True, exist_ok=True)
    assert not (out / "ranker.npz").exists(), f"{out} đã có mô hình: không ghi đè"
    info, frozen, ga_m = construct_ga(N, K, DESIGN, K / N); ga_info = ga_m[info]; dec = SCDecoder(N, frozen); sigma = ebn0_to_sigma(s, K / N)
    cfg = load_config(N, K); a0, _ = tune_alpha_frozen(N, K, cfg)
    rng = np.random.default_rng([TRAIN_SEED, N, K, j, i]); A, F = [], []; frames = errs = gated = lab = 0
    while lab < TARGET:                                          # lô 2000 khung cho tới khi đủ nhãn; dùng mọi khung của các lô đã sinh
        bits = rng.integers(0, 2, (BATCH, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), sigma, rng); u, d = dec.decode(llr)
        e = u[:, info] != bits; w = e.any(axis=1); a = np.abs(d[:, info]); X = det_features(a, np.abs(llr))
        keep = w & (_sigmoid(cfg["pa"] * cfg["det"].logits(X) + cfg["pb"]) > cfg["eta"])
        frames += BATCH; errs += int(w.sum()); gated += int(keep.sum())
        if keep.any():
            Ak = a[keep].astype(np.float32); Fk = np.argmax(e[keep], axis=1)
            cand, _ = build_candidates_and_features_v2(Ak, ga_info, 32, 8, 0.3); lab += int((label_in_candidates(cand, Fk) >= 0).sum())
            A.append(Ak); F.append(Fk)
    A = np.concatenate(A); F = np.concatenate(F); seed = 1100 + 10 * j + i
    model, mu, sd, n_in, n_out = rc.train_ranker(A, F, ga_info, 0.3, seed); assert n_in == lab and n_in + n_out == gated
    model.save(out / "ranker.npz", extra={"mu": mu, "sd": sd, "C": np.int64(32), "n_dscf": np.int64(8), "alpha": np.float64(0.3)})
    cfg["det"].save(out / "gate.npz", extra=dict(N=N, K=K, rep=rep))                 # cổng đóng băng của bài, chép nguyên
    for d_ in (out, rc.MODELS / "rep0"):                                              # alpha theo SNR của lần huấn luyện gốc (đối chứng D_s)
        d_.mkdir(parents=True, exist_ok=True)
        if not (d_ / "alpha_by_snr.json").exists():
            shutil.copyfile(SRC / "models" / "rep0" / "alpha_by_snr.json", d_ / "alpha_by_snr.json")
    g = dict(purpose="EXP-026: ranker of P01 retrained for ONE SNR; gate = frozen logistic gate of the paper (copied, not retrained)", rep=rep, run=j, snr_index=i,
             train_snr_db=s, tag=tag, seeds=dict(train=[TRAIN_SEED, N, K, j, i], init_and_shuffle=seed, test=rc.TEST_SEED), batch_frames=BATCH, target_labelled=TARGET,
             train_frames=frames, train_error_frames=errs, gated_train_error_frames=gated, ranker_train_frames=n_in, dropped_first_error_outside_pool=n_out,
             pool_recall_train=n_in / max(gated, 1), platt_a=cfg["pa"], platt_b=cfg["pb"], eta=cfg["eta"], alpha_tuned=float(a0),
             ranker_hyper=dict(optimizer="Adam", lr=1e-3, epochs=60, batch=512, loss="softmax cross-entropy over the 32 candidates", hidden=24, features=10),
             protocol_sha256=rc.proto_hash(), env=dict(python=platform.python_version(), numpy=np.__version__), elapsed_s=round(time.perf_counter() - t0, 1))
    (out / "gate.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    print(f"rep {rep} (lần {j}, {s} dB): {frames} khung huấn luyện, {errs} khung lỗi, {gated} qua cổng, {n_in} có nhãn (+{n_out} ngoài tập) [{g['elapsed_s']} s]")


def analyse(tag):
    ref = {(float(r["snr"]), r["gate"], r["rule"], int(r["T"])): r for r in csv.DictReader(open(SRC / "variants_20261201.csv", newline="", encoding="utf-8"))}
    res = dict(purpose="EXP-026: per-SNR rankers against the per-SNR DSCF rule D_s, (1024,512), stream 91001", tag=tag, protocol_sha256=rc.proto_hash(), N=N, K=K,
               classification="MEASURED_IN_MIRROR (test stream 91001, exploratory like Table I) + DERIVED (operation counts)", target_labelled=TARGET,
               reps={str(rep_id(j, i)): dict(run=j, train_snr_db=SNRS3[i]) for j in RUNS for i in range(3)}, points={})
    rows, bad, E1, E2 = [], 0, [], []
    CL = ("miss", "multi", "ml0", "rank", "pm", "harm")
    for i, s in enumerate(SNRS3):
        Pt = rc.Point(s, tag); n = Pt.n; a = float(Pt.gates["L0"].mean()); sc_err = int(Pt.wrong_all.sum())
        for r in Pt.reps:
            assert np.array_equal(Pt.gates[f"L{r}"], Pt.gates["L0"]), "mọi bộ xếp hạng mới phải dùng đúng cổng của bài"
        W = {}; C = {}
        def build(name, ru, crule):
            Wm = np.zeros((n, T_MAX), bool)
            for T in range(1, T_MAX + 1):
                Wall, c, _, _, _ = Pt.outcome("L0", ru, T); Wm[:, T - 1] = Wall
                C[(name, T)] = dict(c, C_f=cu.gated_cf("L12", crule, N, K, T, a))
            W[name] = Wm
        for name in ("D0.3", "Da", "Ds", "R"):
            build(name, Pt.rule_of(name, "L0"), "R" if name == "R" else "D")
            for T in range(1, T_MAX + 1):                        # kiểm toàn vẹn: trùng EXP-024 (và qua đó EXP-021)
                r0 = ref[(s, "L0", name, T)]; c = C[(name, T)]
                ok = int(r0["fe"]) == c["fe"] and all(int(r0[f"err_{k}"]) == c[k] for k in CL) and abs(float(r0["C_f"]) - c["C_f"]) < 1e-9
                bad += (not ok)
        for r in Pt.reps[1:]:
            build(f"r{r}", f"r{r}", "R")
        pt = dict(frames=n, sc_errors=sc_err, activation=a, alpha_s=Pt.rep_alpha_snr[0], fe_T4={k: C[(k, 4)]["fe"] for k in ("D0.3", "Da", "Ds", "R")},
                  C_f_T4=dict(D=C[("Ds", 4)]["C_f"], R=C[("R", 4)]["C_f"]), classes_T4={k: {c: C[(k, 4)][c] for c in CL} for k in ("Ds", "R")}, matched={}, mismatched={})
        costD = [C[("Ds", T)]["C_f"] for T in range(1, T_MAX + 1)]
        for j in RUNS:
            for i2 in range(3):
                rep = rep_id(j, i2); nm = f"r{rep}"; c4 = C[(nm, 4)]
                d = dict(rep=rep, run=j, train_snr_db=SNRS3[i2], fe=c4["fe"], classes={c: c4[c] for c in CL}, fe_by_T=[C[(nm, T)]["fe"] for T in range(1, T_MAX + 1)])
                q = rc.mcn(W["Ds"][:, 3], W[nm][:, 3]); q["rel_diff"] = q["fe_b"] / q["fe_a"] - 1; d["eqT_vs_Ds"] = q
                mx = rc.mixture(W[nm][:, 3], W["Ds"], c4["C_f"], costD); d["eqCf_vs_Ds"] = mx
                q2 = rc.mcn(W["R"][:, 3], W[nm][:, 3]); q2["rel_diff"] = q2["fe_b"] / q2["fe_a"] - 1; d["eqT_vs_pooled_R"] = q2
                if i2 == i:
                    pt["matched"][str(j)] = d; E1.append((s, j, q["p"])); E2.append((s, j, mx["p"] if mx else float("nan")))
                    lo, hi = cp_ci(c4["fe"], n)
                    rows.append(dict(snr=s, run=j, rep=rep, train_frames=json.loads((rc.MODELS / f"rep{rep}" / "gate.json").read_text(encoding="utf-8"))["train_frames"],
                                     labelled=json.loads((rc.MODELS / f"rep{rep}" / "gate.json").read_text(encoding="utf-8"))["ranker_train_frames"],
                                     fe_Ds=C[("Ds", 4)]["fe"], fe_R_pooled=C[("R", 4)]["fe"], fe_Rs=c4["fe"], fer_Rs=c4["fe"] / n, fer_lo=lo, fer_hi=hi,
                                     rank_Ds=C[("Ds", 4)]["rank"], rank_R_pooled=C[("R", 4)]["rank"], rank_Rs=c4["rank"], pm_Rs=c4["pm"], harm_Rs=c4["harm"],
                                     eqT_rel=q["rel_diff"], eqT_p=q["p"], eqT_Rs_only_wrong=q["b_only_wrong"], eqT_Ds_only_wrong=q["a_only_wrong"],
                                     eqCf_rel=mx["rel_diff"] if mx else "", eqCf_rd=mx["risk_diff"] if mx else "", eqCf_ci_lo=mx["ci95"][0] if mx else "", eqCf_ci_hi=mx["ci95"][1] if mx else "",
                                     eqCf_p=mx["p"] if mx else "", eqCf_T_low=mx["T_low"] if mx else "", eqCf_theta=mx["theta"] if mx else "",
                                     vs_pooled_rel=q2["rel_diff"], vs_pooled_p=q2["p"]))
                else:
                    pt["mismatched"][f"{j}|{SNRS3[i2]:g}"] = dict(rep=rep, fe=c4["fe"], rel_vs_Ds=q["rel_diff"])
        res["points"][f"{s:g}"] = pt
        print(f"== {s} dB: {n} khung; a {a:.4f}; D0.3 {pt['fe_T4']['D0.3']} Da {pt['fe_T4']['Da']} Ds {pt['fe_T4']['Ds']} R gộp {pt['fe_T4']['R']} | "
              + " ".join(f"R_s[{j}] {pt['matched'][str(j)]['fe']}" for j in RUNS))
        for j in RUNS:
            m = pt["matched"][str(j)]; x = m["eqCf_vs_Ds"]
            print(f"   lần {j}: cùng T {100 * m['eqT_vs_Ds']['rel_diff']:+.1f} % (p = {m['eqT_vs_Ds']['p']:.3g}) | cùng C_f {100 * x['rel_diff']:+.1f} % (p = {x['p']:.3g}, T' = {x['T_low']}, θ = {x['theta']:.3f}) | "
                  f"so với R gộp {100 * m['eqT_vs_pooled_R']['rel_diff']:+.1f} % (p = {m['eqT_vs_pooled_R']['p']:.3g}) | rank {m['classes']['rank']} (Ds {pt['classes_T4']['Ds']['rank']}, R gộp {pt['classes_T4']['R']['rank']})")
    assert bad == 0, f"KHÔNG tái lập EXP-024/EXP-021: {bad} dòng lệch"
    res["integrity"] = dict(rows_compared=3 * 4 * T_MAX, mismatches=int(bad), what="gate L0 with D0.3, Da, Ds and pooled R: fe, six classes and C_f, T = 1..8, against review_checks/variants_20261201.csv")
    for key, fam in (("E1_equal_T", E1), ("E2_equal_expected_Cf", E2)):
        adj = rc.holm([p for _, _, p in fam]); res[f"holm_{key}"] = {f"{s:g}|{j}": dict(p=p, p_holm=h) for (s, j, p), h in zip(fam, adj)}
    for r_ in rows:
        r_["eqT_p_holm"] = res["holm_E1_equal_T"][f"{r_['snr']:g}|{r_['run']}"]["p_holm"]; r_["eqCf_p_holm"] = res["holm_E2_equal_expected_Cf"][f"{r_['snr']:g}|{r_['run']}"]["p_holm"]
    lower = [(r_["snr"], r_["run"]) for r_ in rows if r_["eqCf_rel"] != "" and r_["eqCf_rel"] < 0 and r_["eqCf_p_holm"] < 0.05]
    res["outcome"] = dict(rule="K1 if no (snr, run) has R_s significantly LOWER than D_s at equal expected C_f after Holm (5 %), else K2", significantly_lower_at_equal_Cf=lower,
                          verdict="K1" if not lower else "K2",
                          eqT_rel_range={f"{s:g}": [min(r_["eqT_rel"] for r_ in rows if r_["snr"] == s), max(r_["eqT_rel"] for r_ in rows if r_["snr"] == s)] for s in SNRS3},
                          eqCf_rel_range={f"{s:g}": [min(r_["eqCf_rel"] for r_ in rows if r_["snr"] == s), max(r_["eqCf_rel"] for r_ in rows if r_["snr"] == s)] for s in SNRS3})
    (OUT / f"analysis_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(OUT / f"summary_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    print(f"# saved analysis_{tag}.json, summary_{tag}.csv ({len(rows)} dòng); toàn vẹn: {res['integrity']['rows_compared']} dòng, {bad} lệch; kết cục: {res['outcome']['verdict']} {lower}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train"); a.add_argument("--run", type=int, required=True, choices=RUNS); a.add_argument("--snr-index", type=int, required=True, choices=(0, 1, 2)); a.add_argument("--tag", required=True)
    a = sub.add_parser("run"); a.add_argument("--snr", type=float, required=True, choices=SNRS3); a.add_argument("--tag", required=True)
    a = sub.add_parser("analyse"); a.add_argument("--tag", required=True)
    args = ap.parse_args()
    assert hashlib.sha256(rc.PROTOCOL.read_bytes()).hexdigest() == (OUT / "PROTOCOL_EXP026_20261206.sha256").read_text(encoding="utf-8").split()[0], "đề cương đã bị sửa sau khi băm"
    if args.cmd == "train":
        train(args.run, args.snr_index, args.tag)
    elif args.cmd == "run":
        rc.run(args.snr, args.tag)
    else:
        analyse(args.tag)

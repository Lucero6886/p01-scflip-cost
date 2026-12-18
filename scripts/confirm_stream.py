#!/usr/bin/env python3
"""EXP-027 (ledger C-112): confirmation of the comparisons of P01 on an INDEPENDENT test stream with the whole configuration locked, (1024, 512).

Why (protocol results/confirm_stream/PROTOCOL_EXP027_20261209.md, hashed before the first frame of the stream was generated): the per-SNR
DSCF rule D_s was added to the manuscript after the first test results on stream 91001. The supervisor asked that this post hoc baseline be
checked on an independent test set with every parameter fixed. Stream 95001 was never used before; gate, thresholds, alpha per SNR, ranker,
pool, T and the operation count are those of the manuscript and are verified by SHA-256 before every run and analysis.

The decoding and the bookkeeping are the code of scripts/review_checks.py (EXP-024), imported as a module with its output folder, model
folder, protocol file, replica list and TEST SEED redirected, so that every re-decoding, error class and paired statistic is computed by
the same functions as in the manuscript. Nothing under results/review_checks/ is written.

    python scripts/confirm_stream.py run --snr 1.5 --tag 20261209        (then 2.0, 2.5, 3.0)
    python scripts/confirm_stream.py analyse --tag 20261209
"""
import argparse, csv, hashlib, json, pathlib, shutil, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_checks as rc                                      # noqa: E402  (puts code/, src/ and scripts/ on the path)
import numpy as np                                              # noqa: E402
from review_checks import N, K, T_MAX, cu, cp_ci                # noqa: E402

SRC = ROOT / "results" / "review_checks"                        # EXP-024, read only
OUT = ROOT / "results" / "confirm_stream"
SEED = 95001
rc.OUT = OUT; rc.MODELS = OUT / "models"; rc.PROTOCOL = OUT / "PROTOCOL_EXP027_20261209.md"; rc.REPS = (0,); rc.TEST_SEED = SEED
SNRS = rc.SNRS; CL = ("miss", "multi", "ml0", "rank", "pm", "harm")


def check_locked():
    """every file that defines the configuration must still have the hash recorded before the first run"""
    H = json.loads((OUT / "locked_config_sha256.json").read_text(encoding="utf-8"))
    bad = [f for f, h in H.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    assert not bad, f"cấu hình đã khoá bị đổi: {bad}"
    assert hashlib.sha256(rc.PROTOCOL.read_bytes()).hexdigest() == (OUT / "PROTOCOL_EXP027_20261209.sha256").read_text(encoding="utf-8").split()[0], "đề cương đã bị sửa sau khi băm"
    d = rc.MODELS / "rep0"; d.mkdir(parents=True, exist_ok=True)
    if not (d / "alpha_by_snr.json").exists():                   # the per-SNR alpha of the manuscript, copied unchanged
        shutil.copyfile(SRC / "models" / "rep0" / "alpha_by_snr.json", d / "alpha_by_snr.json")
    assert (d / "alpha_by_snr.json").read_bytes() == (SRC / "models" / "rep0" / "alpha_by_snr.json").read_bytes()
    return len(H)


def analyse(tag):
    res = dict(purpose="EXP-027: confirmation on an independent test stream with the configuration of P01 locked, (1024,512)", tag=tag, protocol_sha256=rc.proto_hash(),
               N=N, K=K, stream=[SEED, N, "idx"], classification="MEASURED_IN_MIRROR (independent stream 95001, confirmatory) + DERIVED (operation counts)",
               script_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), points={}, deviations=[])
    rows, P1, P2, P3, P5 = [], [], [], [], []
    for s in SNRS:
        Pt = rc.Point(s, tag); n = Pt.n; assert n == rc.FRAMES[SNRS.index(s)] and [int(x) for x in Pt.z["seed"]] == [SEED, N, SNRS.index(s)]
        assert str(Pt.z["protocol_sha256"]) == rc.proto_hash() and abs(Pt.tau_r - rc.tau_r()) < 1e-12
        a = float(Pt.gates["L0"].mean()); aH = float(Pt.gates["Hr"].mean()); sc_err = int(Pt.wrong_all.sum()); W = {}; C = {}
        for name in ("D0.3", "Ds", "R"):
            Wm = np.zeros((n, T_MAX), bool)
            for T in range(1, T_MAX + 1):
                Wall, c, _, _, _ = Pt.outcome("L0", Pt.rule_of(name, "L0"), T); Wm[:, T - 1] = Wall
                C[(name, T)] = dict(c, C_f=cu.gated_cf("L12", "R" if name == "R" else "D", N, K, T, a))
            W[name] = Wm
        WH, cH, _, _, _ = Pt.outcome("Hr", Pt.rule_of("Ds", "Hr"), 4); cH = dict(cH, C_f=cu.gated_cf("H", "D", N, K, 4, aH))
        alpha_s = Pt.rep_alpha_snr[0]
        pt = dict(frames=n, sc_errors=sc_err, activation=a, activation_gate_H=aH, tau=Pt.tau_r, alpha_s=alpha_s,
                  fe_T4={k: C[(k, 4)]["fe"] for k in ("D0.3", "Ds", "R")}, fe_by_T={k: [C[(k, T)]["fe"] for T in range(1, T_MAX + 1)] for k in ("D0.3", "Ds", "R")},
                  C_f_T4={k: C[(k, 4)]["C_f"] for k in ("D0.3", "Ds", "R")}, classes_T4={k: {c: C[(k, 4)][c] for c in CL} for k in ("D0.3", "Ds", "R")},
                  floor=C[("R", 4)]["floor"], floor_share_R=C[("R", 4)]["floor"] / C[("R", 4)]["fe"], gate_H_Ds_T4=dict(fe=cH["fe"], C_f=cH["C_f"], classes={c: cH[c] for c in CL}))
        mx = rc.mixture(W["R"][:, 3], W["Ds"], C[("R", 4)]["C_f"], [C[("Ds", T)]["C_f"] for T in range(1, T_MAX + 1)]); pt["P1_equal_expected_Cf_R_vs_Ds"] = mx
        q2 = rc.mcn(W["Ds"][:, 3], W["R"][:, 3]); q2["rel_diff"] = q2["fe_b"] / q2["fe_a"] - 1; pt["P2_equal_T_R_vs_Ds"] = q2
        q5 = rc.mcn(W["Ds"][:, 3], WH); q5["rel_diff"] = q5["fe_b"] / q5["fe_a"] - 1; pt["P5_gate_H_vs_logistic_Ds"] = q5
        P1.append((s, mx["p"] if mx else float("nan"))); P2.append((s, q2["p"])); P5.append((s, q5["p"]))
        if abs(alpha_s - 0.3) > 1e-12:
            q3 = rc.mcn(W["D0.3"][:, 3], W["Ds"][:, 3]); q3["rel_diff"] = q3["fe_b"] / q3["fe_a"] - 1; pt["P3_Ds_vs_D03"] = q3; P3.append((s, q3["p"]))
        else:
            assert np.array_equal(W["D0.3"], W["Ds"]); pt["P3_Ds_vs_D03"] = "identical rules at this SNR (alpha_s = 0.3)"
        lo, hi = cp_ci(C[("R", 4)]["fe"], n)
        rows.append(dict(snr=s, frames=n, sc_errors=sc_err, activation=a, alpha_s=alpha_s, fe_D03=C[("D0.3", 4)]["fe"], fe_Ds=C[("Ds", 4)]["fe"], fe_R=C[("R", 4)]["fe"],
                         fer_R=C[("R", 4)]["fe"] / n, fer_R_lo=lo, fer_R_hi=hi, floor=C[("R", 4)]["floor"], floor_share_R=pt["floor_share_R"],
                         **{f"R_{c}": C[("R", 4)][c] for c in CL}, **{f"Ds_{c}": C[("Ds", 4)][c] for c in CL},
                         Cf_Ds=C[("Ds", 4)]["C_f"], Cf_R=C[("R", 4)]["C_f"], eqT_rel=q2["rel_diff"], eqT_p=q2["p"], eqT_R_only_wrong=q2["b_only_wrong"], eqT_Ds_only_wrong=q2["a_only_wrong"],
                         eqCf_rel=mx["rel_diff"] if mx else "", eqCf_rd=mx["risk_diff"] if mx else "", eqCf_ci_lo=mx["ci95"][0] if mx else "", eqCf_ci_hi=mx["ci95"][1] if mx else "",
                         eqCf_p=mx["p"] if mx else "", eqCf_T_low=mx["T_low"] if mx else "", eqCf_theta=mx["theta"] if mx else "",
                         activation_H=aH, fe_Ds_gate_H=cH["fe"], Cf_Ds_gate_H=cH["C_f"], gateH_rel=q5["rel_diff"], gateH_p=q5["p"]))
        res["points"][f"{s:g}"] = pt
        print(f"== {s} dB: {n} khung; SC {sc_err}; a {a:.4f}; D0.3 {pt['fe_T4']['D0.3']} Ds {pt['fe_T4']['Ds']} R {pt['fe_T4']['R']} | sàn {pt['floor']} ({100 * pt['floor_share_R']:.1f} % của R) | "
              f"cổng H: a {aH:.4f}, Ds {cH['fe']}")
        print(f"   cùng T: R so với Ds {100 * q2['rel_diff']:+.1f} % (p = {q2['p']:.3g}) | cùng C_f: "
              + (f"{100 * mx['rel_diff']:+.1f} % (p = {mx['p']:.3g}, T' = {mx['T_low']}, θ = {mx['theta']:.3f})" if mx else "không xác định")
              + f" | cổng H so với logistic (Ds): {100 * q5['rel_diff']:+.1f} % (p = {q5['p']:.3g})")
    for key, fam in (("P1_equal_expected_Cf", P1), ("P2_equal_T", P2), ("P3_Ds_vs_D03", P3), ("P5_gate_H_vs_logistic", P5)):
        ok = [(s, p) for s, p in fam if p == p]; adj = rc.holm([p for _, p in ok]) if ok else []
        res[f"holm_{key}"] = {f"{s:g}": dict(p=p, p_holm=h) for (s, p), h in zip(ok, adj)}
    for r_ in rows:
        k = f"{r_['snr']:g}"; r_["eqT_p_holm"] = res["holm_P2_equal_T"][k]["p_holm"]; r_["eqCf_p_holm"] = res["holm_P1_equal_expected_Cf"].get(k, {}).get("p_holm", "")
    lower = [r_["snr"] for r_ in rows if r_["eqCf_rel"] != "" and r_["eqCf_rel"] < 0 and r_["eqCf_p_holm"] != "" and r_["eqCf_p_holm"] < 0.05]
    res["outcome"] = dict(rule="K1 if at no SNR R is significantly LOWER than D_s at equal expected C_f after Holm (5 %), else K2", significantly_lower_at_equal_Cf=lower,
                          verdict="K1" if not lower else "K2", P1_undefined_at=[r_["snr"] for r_ in rows if r_["eqCf_rel"] == ""])
    (OUT / f"analysis_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(OUT / f"summary_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    print(f"# saved analysis_{tag}.json, summary_{tag}.csv ({len(rows)} dòng); kết cục: {res['outcome']['verdict']} {lower}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run"); a.add_argument("--snr", type=float, required=True, choices=SNRS); a.add_argument("--tag", required=True)
    a = sub.add_parser("analyse"); a.add_argument("--tag", required=True)
    args = ap.parse_args(); nf = check_locked()
    if args.cmd == "run":
        out = OUT / f"frames_snr{rc.stag(args.snr)}_{args.tag}.npz"; assert not out.exists(), f"{out.name} đã có: không ghi đè (dùng tag khác)"
        print(f"cấu hình khoá: {nf} tệp khớp băm; luồng {SEED}"); rc.run(args.snr, args.tag)
    else:
        analyse(args.tag)

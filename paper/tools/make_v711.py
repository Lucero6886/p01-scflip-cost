#!/usr/bin/env python3
"""P01 v7.11 (ledger C-114): generate EVERY number, table and figure of the manuscript from the result files.

v7.11 answers the supervisor's 33 annotations on the PDF of v7.10-update (18/12/2026). What differs from tools/make_v710.py
(the code down to the marker "v7.11: new numbers" is the code of make_v710.py; every number that v7.10 printed keeps its value
except the two keys listed in CHANGED, which the script asserts):
  * annotation 19: SCL-2 behind the same gate (EXP-030, post hoc) was counted on 12/12 without the PM update of the first SC pass,
    whereas Eq. (4) charges it on every frame. Its count now follows Eq. (4): (1 + N/S) + gate/S + a C_f(SCL-2), from
    scripts/posthoc_gated_scl_v2.py -> posthoc_gated_scl/analysis_20261218.json (no error count changes). The count of gated SCL-2
    lies 4-20 % below that of the gated flip decoder instead of 12-24 % (keys gscl.cnt.lo, gscl.cnt.hi);
  * annotations 22 and 25: the FER figure (Fig. 3) draws the FER of the ideal ranker, E_floor / J, computed on the DEVELOPMENT
    stream of that figure (3150 and 2215 frames at 1.5 and 2.0 dB), not on the locked stream of Fig. 4 (3103 and 2307);
  * annotation 18: numbers of stored frames of the training and validation sets (all failures + the subsampled correct frames);
  * annotation 24: design SNR of the three further codes (caption of Fig. 2(b));
  * annotation 15: the text no longer mentions Platt scaling; the script asserts the check that justifies it
    (scripts/gate_platt_invariance.py -> review_checks/gate_platt_invariance_N1024_K512_20261218.json: every Platt slope is positive
    and the 99 % rule applied to the raw logits activates exactly the same stored validation and test frames).
The description below is that of make_v710.py.


v7.10 answers the supervisor's 43 annotations on the PDF of v7.9 (12/12/2026). What differs from tools/make_v79.py
(the number-building part down to the marker "v7.10: new numbers" is the code of make_v79.py, and every number that
v7.9 printed keeps its value except the keys listed in CHANGED, which the script asserts):
  * the main result is the locked stream of EXP-027: floor shares, the genie headroom and the budget figure (Fig. 4) use it;
    Table II (operating points) and Fig. 3 (FER against C_f) stay on the development stream 91001, where SCL-2 and SCL-4 ran on the
    same frames. Paper numbering of v7.10: Table I = operation count, Table II = operating points, Fig. 2 = robustness of R against D_s,
    Fig. 3 = FER against C_f, Fig. 4 = error budget (table1_v711.tex holds the operating points, table2_v711.tex the operation count);
  * the FER figure has one panel: the FER against the SNR (panel (a) of v7.9) repeated the table (annotation 27);
  * Fig. 2: the 95 % interval of delta = F_A/F_B - 1 is exp(ln RR +- 1.96 se) - 1 with the delta-method se of ln RR, which includes
    the variability of F_B (annotation 29); panel (b) adds equal expected C_f for the three further codes (annotation 33), from
    EXP-028 (eqcf_codes/, tag 20261212: the EXP-021 frames decoded again with per-frame outcomes, every count reproduced);
  * the per-SNR threshold of gate H against SCL-2 in all four codes (EXP-023, protocol addendum 2), for the abstract and conclusion;
  * worst-case count of an activated frame (annotation 26), size of the 3.0 dB validation stream (annotation 13).
Sources: EXP-021 (regime_study/, tag 20261128), EXP-023 (gate_control/, tag 20261129), EXP-024 (review_checks/, tag 20261201),
EXP-025 (tag 20261204) and its correction (tag 20261209), EXP-026 (ranker_per_snr/, tag 20261206), EXP-027 (confirm_stream/, tag 20261209),
EXP-028 (eqcf_codes/, tag 20261212),
the SCL cross-checks (external_xcheck/), the frozen sweep (selective_v2/), the training records (sc_error_dataset/, failure_detector/, quantization/).

Outputs (in <out_dir>):
  numbers_v711.tex, table1_v711.tex, table2_v711.tex, addresses_v711.md, changes_v711.md
  figdata_v711.json     every value that is drawn in Figs. 2 to 4 (so that --check also covers the figures)
  ../figures/fig2_robust_v711.pdf, fig3_fer_v711.pdf, fig4_budget_v711.pdf (+ .png): Figs. 2 to 4 of the paper (v7.10 order: robustness, FER, budget)
  ../figures/extra_cost_v711.pdf (+ .png): the count against the activation rate (Fig. 2 of v7.8) with the second SCL-2 line;
                                          left out of the paper to keep five pages, its numbers are in the text

Usage:  python make_v711.py <research/results> <manuscripts_dir> [--check <manuscript.tex>]
With --check the script regenerates everything in memory, compares with the files on disk, verifies that every
\\V{key} of the manuscript is defined and that each figure file exists and is included exactly once. Exit code 1 on any difference.
--check needs numpy and scipy; writing the figures also needs matplotlib (the requirements of the repository).
"""
import csv, json, math, re, sys, pathlib

TAG, TAG4 = "20261128", "20261201"
RES = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2])
CHECK = pathlib.Path(sys.argv[sys.argv.index("--check") + 1]) if "--check" in sys.argv else None
RS = RES / "regime_study"; RC = RES / "review_checks"
SNRS = (1.5, 2.0, 2.5, 3.0)
EXTRA = ((512, 256), (1024, 256), (1024, 768))
rd = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
js = lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

main = rd(RS / f"N1024_K512_{TAG}.csv")
pairs = rd(RS / f"N1024_K512_{TAG}_pairs.csv")
meta = js(RS / f"N1024_K512_{TAG}.meta.json")
ana = js(RS / f"analysis_N1024_K512_{TAG}.json")              # EXP-021: used for SCL-4 on the same frames only
a07 = rd(RS / f"N1024_K512_{TAG}_a07.csv")
sweep = rd(RES / "selective_v2" / "selective_sweep.csv")
xc = js(RES / "external_xcheck" / "sc_vs_pypolarcodes_20261127.json")
A4 = js(RC / f"analysis_{TAG4}.json"); var = rd(RC / f"variants_{TAG4}.csv"); cuw = js(RC / f"cost_unit_weight_N1024_K512_{TAG4}.json")
XS = js(RES / "external_xcheck" / f"scl_xcheck_{TAG4}.json")
TAG7 = "20261204"                                             # EXP-025: checks asked for by the comments on v7.4
CGH = js(RC / f"cost_gate_h_ranker_N1024_K512_{TAG7}.json"); MLM = js(RC / f"ml_margin_{TAG7}.json")
TIE = js(RES / "external_xcheck" / f"scl_tie_diagnosis_{TAG7}.json"); DPM = js(RES / "external_xcheck" / f"scl2_double_pm_{TAG7}.json")
QR = js(RES / "quantization" / "quant_report.json")["N1024"]; MV = js(RES / "failure_detector" / "metrics_val.json")["lr_N1024"]
F_CGH = f"review_checks/cost_gate_h_ranker_N1024_K512_{TAG7}.json"
TAG9 = "20261209"                                             # v7.9: corrected count of R behind gate H, late-start SCL-2, EXP-027
CGH2 = js(RC / f"cost_gate_h_ranker_N1024_K512_{TAG9}.json"); F_CGH2 = f"review_checks/cost_gate_h_ranker_N1024_K512_{TAG9}.json"
LATE = js(RC / f"cost_scl2_late_orderings_N1024_K512_{TAG9}.json"); F_LATE = f"review_checks/cost_scl2_late_orderings_N1024_K512_{TAG9}.json"
E27 = js(RES / "confirm_stream" / f"analysis_{TAG9}.json"); F_E27 = f"confirm_stream/analysis_{TAG9}.json"
PREP = js(RES / "gate_control" / "prepare_N1024_K512_20261129.json")
AUD = js(RC / "models" / "rep0" / "audit.json")
REPG = {r: js(RC / "models" / f"rep{r}" / "gate.json") for r in (1, 2, 3)}
REPA = {r: js(RC / "models" / f"rep{r}" / "alpha_by_snr.json") for r in (0, 1, 2, 3)}
assert A4["reproduction_of_EXP021"]["mismatches"] == 0 and A4["reproduction_of_EXP021"]["rows_compared"] == 96
PH = A4["protocol_sha256"]
assert all(REPG[r]["protocol_sha256"] == PH for r in REPG) and AUD["protocol_sha256"] == PH
UW = cuw["unit_weights"]; S = 10240; assert UW["S"] == S

F_MAIN = f"regime_study/N1024_K512_{TAG}.csv"; F_PAIR = f"regime_study/N1024_K512_{TAG}_pairs.csv"
F_META = f"regime_study/N1024_K512_{TAG}.meta.json"
F_A4 = f"review_checks/analysis_{TAG4}.json"; F_VAR = f"review_checks/variants_{TAG4}.csv"; F_CUW = f"review_checks/cost_unit_weight_N1024_K512_{TAG4}.json"
RULE4 = {"dscf": "D0.3", "dscf_a": "Da", "nn2": "R"}
sk = lambda s: f"{s:g}".replace(".", "p")          # 1.5 -> 1p5
P4 = lambda s: A4["points"][f"{s:g}"]


def row(s, m, T=4, src=main):
    return next(r for r in src if abs(float(r["snr"]) - s) < 1e-9 and r["method"] == m and int(r["T"]) == T)


def pr(s, pair, Ta, Tb, src=pairs):
    return next(r for r in src if abs(float(r["snr"]) - s) < 1e-9 and r["pair"] == pair and int(r["T_a"]) == Ta and int(r["T_b"]) == Tb)


def vrow(s, gate, rule, T=4):
    return next(r for r in var if abs(float(r["snr"]) - s) < 1e-9 and r["gate"] == gate and r["rule"] == rule and int(r["T"]) == T)


def cf(s, m, T=4, gate="L0"):
    return float(vrow(s, gate, RULE4.get(m, m), T)["C_f"])


def scl_cf(L):
    return float(UW[f"scl{L}"])


def sci(x, d=3):
    m, e = f"{x:.{d}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def th(n):
    """IEEE style: no separator up to four digits, thin spaces from five digits on."""
    s = str(int(n))
    return s if len(s) <= 4 else f"{int(n):,}".replace(",", "\\,")


def pval(p):
    if p < 1e-300:
        return "<10^{-300}"
    if p < 1e-3:
        return sci(p, 1)
    return f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


def pbound(p):
    """upper bound for "p <= ...": rounded UP at the precision pval would print (v7.10 audit: 0.0065 printed as 0.006 was wrong)"""
    d = 2 if p >= 0.01 else 3
    assert 1e-3 <= p < 1, p
    return f"{math.ceil(p * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


assert pbound(0.0065) == "0.007" and pbound(0.031) == "0.04" and pbound(0.03) == "0.03"


def pshort(p):
    if p < 1e-10:
        return "<\\!10^{-10}"
    if p < 1e-3:
        m, e = f"{p:.0e}".split("e")
        return f"{m}\\!\\cdot\\!10^{{{int(e)}}}"
    return f"{p:.2f}"


def pct(x, d=1, sign=False):
    return f"{100 * x:+.{d}f}" if sign else f"{100 * x:.{d}f}"


def rel(a, b):
    return a / b - 1.0


V = {}                      # key -> (printed string, source)


def put(key, val, src):
    assert key not in V, key
    assert re.fullmatch(r"[a-z0-9.]+", key), key
    V[key] = (str(val), src)


# ------------------------------------------------------------------ consistency of the sources
for s in SNRS:                                           # EXP-021 reproduces the frozen sweep, EXP-024 reproduces EXP-021
    for m in ("dscf", "nn2"):
        for T in (1, 2, 4):
            fz = next(r for r in sweep if int(r["N"]) == 1024 and float(r["snr"]) == s and r["method"] == m and int(r["T"]) == T)
            assert int(fz["fe_end"]) == int(row(s, m, T)["fe_end"]), (s, m, T)
    for m in ("dscf", "dscf_a", "nn2"):
        for T in range(1, 9):
            r0, r4 = row(s, m, T), vrow(s, "L0", RULE4[m], T)
            assert all(int(r0[a]) == int(r4[b]) for a, b in (("fe_end", "fe"), ("err_rank", "err_rank"), ("err_pm", "err_pm"), ("err_harm", "err_harm"), ("floor", "floor")))
            assert abs(float(r0["cost_multiplier"]) - float(r4["C_m"])) < 1e-9
AT = meta["points"]["2"]["alpha_tuned"]
assert all(meta["points"][k]["alpha_tuned"] == AT for k in meta["points"]) and A4["points"]["2"]["rep_alpha"]["0"] == AT
NAME = {"dscf": "d3", "dscf_a": "dt", "nn2": "nn", "nn2_a": "nt"}

# ------------------------------------------------------------------ numbers: marginals, budgets, floor
put("alpha.tuned", f"{AT:g}", F_META + " alpha_tuned")
tab = meta["alpha_validation_table"]
put("alpha.cov.default", f"{tab['0.3']:.3f}", F_META + " alpha_validation_table[0.3]")
put("alpha.cov.tuned", f"{tab[str(AT)]:.3f}", F_META + f" alpha_validation_table[{AT}]")
for s in SNRS:
    p = meta["points"][f"{s:g}"]; n = p["frames"]
    put(f"frames.{sk(s)}", th(n), F_META)
    put(f"act.pct.{sk(s)}", f"{100 * p['activation_rate']:.1f}", F_META)
    put(f"miss.pct.{sk(s)}", f"{100 * p['err_miss'] / p['frame_errors_sc']:.1f}", F_META + " err_miss / frame_errors_sc")
    for m in ("dscf", "dscf_a", "nn2"):
        for T in (1, 2, 4, 5, 8):
            r = row(s, m, T)
            put(f"fe.{NAME[m]}.{sk(s)}.t{T}", th(r["fe_end"]), F_MAIN)
            put(f"fer.{NAME[m]}.{sk(s)}.t{T}", sci(float(r["fer_end"])), F_MAIN)
        r = row(s, m, 4); fe = int(r["fe_end"])
        put(f"floorshare.{NAME[m]}.{sk(s)}", f"{100 * p['floor'] / fe:.1f}", F_MAIN + " floor / fe_end, T=4")
        put(f"rankshare.{NAME[m]}.{sk(s)}", f"{100 * int(r['err_rank']) / fe:.1f}", F_MAIN + " err_rank / fe_end, T=4")
        put(f"headroom.{NAME[m]}.{sk(s)}", f"{100 * (1 - p['floor'] / fe):.1f}", F_MAIN + " 1 − floor / fe_end, T=4")
        for k in ("rank", "pm", "harm"):
            put(f"e.{k}.{NAME[m]}.{sk(s)}", th(r[f"err_{k}"]), F_MAIN + " T=4")
        put(f"cm.{NAME[m]}.{sk(s)}", f"{float(r['cost_multiplier']):.3f}", F_MAIN + " cost_multiplier, T=4")
        put(f"cf.{NAME[m]}.{sk(s)}", f"{cf(s, m):.2f}", F_VAR + f" gate L0, rule {RULE4[m]}, C_f, T=4 (count version 3)")
    for k in ("miss", "multi", "ml0"):
        put(f"e.{k}.{sk(s)}", th(p[f"err_{k}"]), F_META)
        put(f"e.{k}.pctfloor.{sk(s)}", f"{100 * p[f'err_{k}'] / p['floor']:.0f}", F_META)
_fs = [float(V[f"floorshare.nn.{sk(s)}"][0]) for s in SNRS]          # the text quotes the range as (2.5 dB, 3.0 dB)
assert min(_fs) == _fs[2] and max(_fs) == _fs[3]
put("pm.dev", sci(max(meta["points"][k]["pm_identity"]["max_abs_dev"] for k in meta["points"]), 1), F_META + " pm_identity.max_abs_dev")
put("pm.checked", sci(8 * sum(meta["points"][k]["pm_identity"]["checked"] for k in meta["points"]), 1), F_META + " 8 × pm_identity.checked")
assert all(meta["points"][k]["pm_identity"]["argmin_disagreements"] == 0 and meta["points"][k]["ml_type_violations"] == 0 for k in meta["points"])

# ------------------------------------------------------------------ numbers: paired comparisons at equal T (EXP-021 pairs file)
for s in SNRS:
    for pa, key in (("dscf_a|nn2", "nn.dt"), ("dscf|nn2", "nn.d3"), ("dscf|dscf_a", "dt.d3")):
        for T in (1, 2, 4, 8):
            r = pr(s, pa, T, T)                       # n10: a wrong only ; n01: b wrong only ; delta = b relative to a
            put(f"eqt.{key}.{sk(s)}.t{T}.delta", pct(rel(int(r["fe_b"]), int(r["fe_a"])), 1, True), F_PAIR + f" {pa} ({T},{T})")
            put(f"eqt.{key}.{sk(s)}.t{T}.disc", f"{r['n01']}{{:}}{r['n10']}", F_PAIR + f" {pa} ({T},{T}): b-only wrong : a-only wrong")
            put(f"eqt.{key}.{sk(s)}.t{T}.p", pval(float(r["mcnemar_exact_p"])), F_PAIR + f" {pa} ({T},{T})")
    # equal expected complexity, recomputed in EXP-024 with count version 3 (C_m is unchanged, C_f moves in the 4th digit)
    eb = P4(s)["equal_expected_budget_L0"]
    for comp, key in (("Da", "nn.dt"), ("D0.3", "nn.d3")):
        for scope, sc in (("C_m", "cm"), ("C_f", "cf")):
            for T in (1, 2, 4, 8):
                k = f"R@T{T}|{comp}|{scope}"
                if k not in eb:
                    continue
                e = eb[k]; src = F_A4 + f" points[{s:g}].equal_expected_budget_L0[{k}]"
                put(f"eqb.{sc}.{key}.{sk(s)}.t{T}.delta", pct(e["rel_diff"], 1, True), src)
                put(f"eqb.{sc}.{key}.{sk(s)}.t{T}.p", pval(e["p"]), src)
                put(f"eqb.{sc}.{key}.{sk(s)}.t{T}.theta", f"{e['theta']:.2f}", src)
                put(f"eqb.{sc}.{key}.{sk(s)}.t{T}.tlow", e["T_low"], src)
                ex = int(f"{abs(e['risk_diff']):.2e}".split("e")[1])
                put(f"eqb.{sc}.{key}.{sk(s)}.t{T}.rd", sci(e["risk_diff"], 2), src)
                put(f"eqb.{sc}.{key}.{sk(s)}.t{T}.ci", f"[{e['ci95'][0] / 10 ** ex:.2f},\\,{e['ci95'][1] / 10 ** ex:.2f}]\\times10^{{{ex}}}", src)
# C_m-based mixtures must equal those of EXP-021 (same costs, same frames)
for s in SNRS:
    for k4, k1 in (("R@T4|Da|C_m", "nn2@T4|dscf_a|C_m"), ("R@T4|D0.3|C_m", "nn2@T4|dscf|C_m")):
        a, b = P4(s)["equal_expected_budget_L0"][k4], ana["points"][f"{s:g}"]["equal_expected_budget"][k1]
        assert abs(a["risk_diff"] - b["risk_diff"]) < 1e-12 and abs(a["theta"] - b["theta"]) < 1e-9

# alpha = 0.7 at 1.5 dB (the per-SNR validation optimum): rule "Ds" of EXP-024, checked against the EXP-021 run with alpha = 0.7
r7 = row(1.5, "dscf_a", 4, a07); d15 = P4(1.5)["P1_replicas"]["L0"]
assert abs(float(r7["alpha"]) - 0.7) < 1e-9 and d15["alpha_this_snr"] == 0.7 and d15["fe"]["Ds"] == int(r7["fe_end"])
put("abs.a07.eqt", pct(abs(d15["eqT_R_vs_Ds"]["rel_diff"]), 1), F_A4 + " points[1.5].P1_replicas.L0.eqT_R_vs_Ds")
put("a07.near.fe.t5", th(d15["R_T4_vs_Ds_T5"]["fe_a"]), F_A4 + " points[1.5].P1_replicas.L0.R_T4_vs_Ds_T5 (DSCF, alpha 0.7, T = 5)")
put("a07.near.p", pval(d15["R_T4_vs_Ds_T5"]["p"]), F_A4 + " points[1.5].P1_replicas.L0.R_T4_vs_Ds_T5")

# ------------------------------------------------------------------ numbers: normalized unit-weight count (version 3)
C = cuw["components"]
gsum = lambda key: sum(i["ops"] for i in C["gate_L12"] if any(k in i["item"] for k in key))
stream = gsum(("min of K", "sum of K leaf", "three threshold", "min of N", "sum of N")); std = gsum(("std",)); quant = gsum(("quantile",)); dot = gsum(("inner product", "threshold comparison"))
G = UW["gate_L12_ops"]; GH = UW["gate_H_ops"]; PD, PRk = UW["P_D_T4"], UW["P_R_T4"]
assert stream + std + quant + dot == G and stream == 5 * 512 + 2 * 1024 - 4 and std == 2 * 512 + 3 and dot == 13 and GH == 512
put("cost.gate.sc", f"{G / S:.2f}", F_CUW + " gate_L12_ops / S")
put("cost.gate.stream.sc", f"{stream / S:.2f}", F_CUW + " minima, sums, threshold counts")
put("cost.gate.std.sc", f"{std / S:.2f}", F_CUW + " standard deviation")
put("cost.gate.quant.sc", f"{quant / S:.2f}", F_CUW + " quantile selection + interpolation")
put("gate.h.sc", f"{GH / S:.2f}", F_CUW + " gate_H_ops / S")
put("gate.saving.pct", f"{100 * (1 - GH / G):.0f}", F_CUW + " 1 − gate_H_ops / gate_L12_ops")
put("cost.over.cm", f"{8448 / S:.3f}", "8448 / S")
put("cost.over.cf", f"{(PRk - PD) / S:.2f}", F_CUW + " (P_R − P_D) / S at T=4")
for L in (2, 4):
    put(f"cost.scl{L}.cf", f"{scl_cf(L):.2f}", F_CUW + f" unit_weights.scl{L}")
put("cost.scl2.late", f"{UW['scl2_late']:.2f}", F_CUW + " unit_weights.scl2_late (second path started at the first information bit)")
put("scl.firstinfo", UW["first_info_bits"][0] + 1, F_CUW + " first_info_bits[0] + 1 (1-based position)")
be = UW["breakeven"]
put("cost.breakeven.d", f"{100 * be['L12_D']:.1f}", F_CUW + " breakeven.L12_D"); put("cost.breakeven.nn", f"{100 * be['L12_R']:.1f}", F_CUW + " breakeven.L12_R")
put("cost.breakeven.h.d", f"{100 * be['H_D']:.1f}", F_CUW + " breakeven.H_D")
# v7.7 (EXP-025): gate H supplies only the minimum of the leaf magnitudes, so the mean and the count that the inputs of R need are charged to each activation
bq = CGH["breakeven_against_scl2"]; assert abs(bq["H_R_as_in_exp024"] - be["H_R"]) < 1e-12 and abs(bq["H_D_unchanged"] - be["H_D"]) < 1e-12
PRH1 = CGH["P_R_T4"]["behind_gate_H"]; assert CGH["P_R_T4"]["behind_logistic_gate"] == PRk and PRH1 - PRk == CGH["P_R_T4"]["extra"] == 2 * 512 - 1
# v7.9 (EXP-025 corrected, 09/12/2026): behind gate H the 32 smallest leaf magnitudes that the pool of R needs are not a by-product of the gate
P2_ = CGH2["P_R_T4"]; PRH = P2_["behind_gate_H"]; POOLSEL = P2_["pool_selection"]
assert P2_["behind_logistic_gate"] == PRk and P2_["behind_gate_H_exp025"] == PRH1 and PRH == PRH1 + POOLSEL and POOLSEL == (512 - 1) + 31 * 9 and CGH2["P_D_T4"] == PD
bq2 = CGH2["breakeven_against_scl2"]; assert all(abs(bq2[k_] - be[k_]) < 1e-12 for k_ in ("L12_D", "L12_R", "H_D")) and abs(CGH2["breakeven_H_R_exp025"] - bq["H_R_with_frame_statistics"]) < 1e-12
be = dict(be, H_R=bq2["H_R"]); assert bq2["H_R"] < bq["H_R_with_frame_statistics"]
put("cost.breakeven.h.nn", f"{100 * be['H_R']:.1f}", F_CGH2 + " breakeven_against_scl2.H_R (with frame statistics and pool selection)")
put("cost.pr.h.sc", f"{PRH / S:.2f}", F_CGH2 + " P_R_T4.behind_gate_H / S"); put("cost.rstats.ops", th(PRH1 - PRk), F_CGH + " P_R_T4.extra = 2K − 1")
put("cost.rpool.ops", th(POOLSEL), F_CGH2 + " P_R_T4.pool_selection = sel(K, 32)")
put("cost.over.cf.h", f"{(PRH - PD) / S:.2f}", F_CGH2 + " (P_R with gate H − P_D) / S at T=4")
# v7.9: SCL-2 whose second path starts at the first information bit; break-even activation rates against that count
bl = CGH2["breakeven_against_scl2_late_start"]; SCL2L = CGH2["scl2"]["second_path_from_the_first_information_bit"]
assert abs(SCL2L - UW["scl2_late"]) < 1e-12 and abs(CGH2["scl2"]["all_paths_from_the_first_bit"] - float(UW["scl2"])) < 1e-12 and CGH2["scl2"]["first_information_position_1based"] == UW["first_info_bits"][0] + 1
for k_, n_ in (("L12_D", "d"), ("L12_R", "nn"), ("H_D", "h.d"), ("H_R", "h.nn")):
    put(f"cost.be.late.{n_}", f"{100 * bl[k_]:.1f}", F_CGH2 + f" breakeven_against_scl2_late_start.{k_}")
base = 1 + 1024 / S + G / S
put("cost.base", f"{base:.2f}", "1 + N/S + G/S  (a = 0)")
a2 = float(vrow(2.0, "L0", "R")["activation_rate"]); cfr = cf(2.0, "nn2"); add = cfr - 1
assert abs(cfr - ((1 + 4 * a2) * (1 + 1024 / S) + (G + a2 * PRk) / S)) < 1e-9
put("cost.share.retry", f"{100 * (4 * a2) / add:.0f}", "a·T / (C_f − 1), R, 2.0 dB")
put("cost.share.gate", f"{100 * (G / S) / add:.0f}", "(G/S) / (C_f − 1)")
put("cost.share.ranker", f"{100 * (a2 * PRk / S) / add:.0f}", "a·P_R/S / (C_f − 1)")
put("cost.share.pm", f"{100 * ((1 + 4 * a2) * 1024 / S) / add:.0f}", "(1 + aT)·N/S / (C_f − 1)")
put("xc.frames", th(4000), "external_xcheck/sc_vs_pypolarcodes_20261127.json")
assert sum(v["frames"] for v in xc["points"].values()) == 4000 and all(v["frames_with_any_mismatch"] == 0 for v in xc["points"].values())
sm = cuw["sensitivity"]["summary"]; so = cuw["sensitivity"]["orderings"]["2"]
put("sens.combos", cuw["sensitivity"]["combos"], F_CUW + " sensitivity.combos")
put("sens.gate.lo", f"{sm['gate_L12']['min']:.2f}", F_CUW); put("sens.gate.hi", f"{sm['gate_L12']['max']:.2f}", F_CUW)
put("sens.scl2.lo", f"{sm['scl2']['min']:.2f}", F_CUW); put("sens.scl2.hi", f"{sm['scl2']['max']:.2f}", F_CUW)
assert so["scl2_below_L12_D"] == so["L12_D_below_L12_R"] == so["H_D_below_scl2"] == so["combos"] == 243   # the three orderings stated in Sec. IV

# ------------------------------------------------------------------ numbers: training data, pool recall (P2)
cs = [r for r in rd(RES / "sc_error_dataset" / "collection_summary.csv") if r["N"] == "1024"]
tr = [r for r in cs if r["split"] == "train"]; va = [r for r in cs if r["split"] == "val"]
assert [r["frames_simulated"] for r in tr] == ["8400", "17500", "35000"] and [r["frames_simulated"] for r in va] == ["1800", "3750", "7500"]
tot = sum(int(r["frame_errors_stream"]) for r in tr)
for i, (r, v) in enumerate(zip(tr, va), 1):
    put(f"train.fe.{i}", th(r["frame_errors_stream"]), "sc_error_dataset/collection_summary.csv (train)")
    put(f"val.fe.{i}", th(v["frame_errors_stream"]), "sc_error_dataset/collection_summary.csv (val)")
    put(f"train.share.{i}", f"{100 * int(r['frame_errors_stream']) / tot:.1f}", "sc_error_dataset/collection_summary.csv")
at = AUD["audit"]["train"]["total"]; F_AUD = "review_checks/models/rep0/audit.json"
assert at["error_frames"] == tot
put("train.gated", th(at["gated_error_frames"]), F_AUD); put("train.outpool", at["outside_pool"], F_AUD)
put("train.labelled", th(at["first_error_in_pool"]), F_AUD); put("train.pool.recall", f"{100 * AUD['audit']['train']['pool_recall']:.1f}", F_AUD)
put("pool.recall.min", f"{100 * min(P4(s)['P2_pool']['pool_recall'] for s in SNRS):.1f}", F_A4 + " min over SNR of P2_pool.pool_recall")
for s in (1.5, 2.0):
    q = P4(s)["P2_pool"]; assert q["rank_R_T4"] == int(row(s, "nn2")["err_rank"])
    put(f"pool.rank.out.{sk(s)}", q["rank_R_T4_outside_pool"], F_A4 + f" points[{s:g}].P2_pool.rank_R_T4_outside_pool")
abs_ = js(RS / f"alpha_validation_by_snr_N1024_K512_{TAG}.json")
for s in (1.5, 2.0, 2.5):
    put(f"alpha.snr.{sk(s)}", f"{abs_['by_snr'][f'{s:g}']['best_alpha']:g}", f"regime_study/alpha_validation_by_snr_N1024_K512_{TAG}.json best_alpha")
    assert REPA[0]["by_snr"][f"{s:g}"]["best_alpha"] == abs_["by_snr"][f"{s:g}"]["best_alpha"]

# ------------------------------------------------------------------ numbers: ties (P3)
dec = 0; ties = 0; mingap = 1e9; dis = 0; q3t = 0; q3d = 0; q3max = 0.0
for s in SNRS:
    t3 = P4(s)["P3_ties"]
    for k, v in t3.items():
        if k == "first_pass_vs_transmitted_word":
            assert v["min_abs_metric_gap"] > 50 * v["tolerance_used"]          # ML0 is the same with < or <=
            continue
        dec += v["decisions"]; ties += v["exact_ties"]; mingap = min(mingap, v["min_gap"]); dis += v["argmin_disagreements_pm_vs_channel_metric"]
        if "rounded_pm" in v:
            q = v["rounded_pm"]["q3"]; q3t += q["frames_with_tied_minimum"]; q3d += v["decisions"]; q3max = max(q3max, abs(q["fe"] - q["fe_float"]) / q["fe_float"])
assert ties == 0 and dis == 0
put("tie.decisions", sci(dec, 1), F_A4 + " Σ P3_ties.*.decisions (three rules, T = 4 and 8, four SNRs)")
put("tie.mingap", sci(mingap, 1), F_A4 + " min P3_ties.*.min_gap")
put("tie.q3.pct", f"{100 * q3t / q3d:.1f}", F_A4 + " Σ rounded_pm.q3.frames_with_tied_minimum / Σ decisions (T = 4)")
put("tie.q3.maxchange", f"{100 * q3max:.1f}", F_A4 + " max |fe(q3) − fe| / fe (T = 4)")

# ------------------------------------------------------------------ numbers: training runs (P1)
RUNS = ("L0", "L1", "L2", "L3"); R1 = lambda s, g: P4(s)["P1_replicas"][g]
pooled = [R1(2.0, g)["alpha_tuned"] for g in RUNS]
assert pooled == [0.5, 0.5, 0.5, 0.7]                                       # "0.5 in three of the four runs and 0.7 in one"
crit = [meta["alpha_validation_table"]] + [REPG[r]["alpha_validation_table"] for r in (1, 2, 3)]
put("rep.crit.maxgap", f"{max(abs(c['0.5'] - c['0.7']) for c in crit):.3f}", "max over runs of |criterion(0.5) − criterion(0.7)| (meta / models/rep*/gate.json)")
per = {s: [REPA[r]["by_snr"][f"{s:g}"]["best_alpha"] for r in (0, 1, 2, 3)] for s in (1.5, 2.0, 2.5)}
assert set(per[1.5]) == {0.7} and set(per[2.0]) <= {0.4, 0.5} and set(per[2.5]) == {0.3}       # "0.7 at 1.5 dB, 0.4 or 0.5 at 2.0 dB, 0.3 at 2.5 dB"
F_R = F_A4 + " P1_replicas (four training runs)"
d2 = [R1(2.0, g)["eqT_R_vs_Ds"]["rel_diff"] for g in RUNS]
put("rep.eqt.ds.2.lo", pct(min(d2), 1, True), F_R + " eqT_R_vs_Ds, 2.0 dB, min"); put("rep.eqt.ds.2.hi", pct(max(d2), 1, True), F_R + " eqT_R_vs_Ds, 2.0 dB, max")
c2 = [R1(2.0, g)["eqB_C_f_R_vs_Ds"]["rel_diff"] for g in RUNS]; m2 = [R1(2.0, g)["eqB_C_m_R_vs_Ds"]["rel_diff"] for g in RUNS]
assert min(c2) > 0 and min(m2) > 0 and all(R1(2.0, g)["eqB_C_f_R_vs_Ds"]["p"] < 1e-6 for g in RUNS)
put("rep.eqb.cf.ds.2.lo", pct(min(c2), 1), F_R + " eqB_C_f_R_vs_Ds, 2.0 dB, min"); put("rep.eqb.cf.ds.2.hi", pct(max(c2), 1), F_R + " eqB_C_f_R_vs_Ds, 2.0 dB, max")
d15l = [R1(1.5, g)["eqT_R_vs_Ds"]["rel_diff"] for g in RUNS]; c15 = [R1(1.5, g)["eqB_C_f_R_vs_Ds"] for g in RUNS]
assert max(d15l) < 0 and all(c["rel_diff"] > 0 or c["p"] > 0.05 for c in c15)                 # "never better at equal expected C_f"
put("rep.eqt.ds.1p5.lo", pct(min(abs(x) for x in d15l), 1), F_R + " |eqT_R_vs_Ds|, 1.5 dB, min"); put("rep.eqt.ds.1p5.hi", pct(max(abs(x) for x in d15l), 1), F_R + " |eqT_R_vs_Ds|, 1.5 dB, max")
d25 = [R1(2.5, g)["eqT_R_vs_D0.3"] for g in RUNS]
assert all(x["rel_diff"] > 0 and x["p"] < 1e-6 for x in d25)
put("rep.eqt.d3.2p5.lo", pct(min(x["rel_diff"] for x in d25), 1), F_R + " eqT_R_vs_D0.3, 2.5 dB, min"); put("rep.eqt.d3.2p5.hi", pct(max(x["rel_diff"] for x in d25), 1), F_R + " eqT_R_vs_D0.3, 2.5 dB, max")
fl = [R1(s, g)["floor_share_R"] for s in SNRS for g in RUNS]
put("rep.floor.lo", pct(min(fl), 1), F_R + " floor_share_R, min over runs and SNRs"); put("rep.floor.hi", pct(max(fl), 1), F_R + " floor_share_R, max over runs and SNRs")
put("rep3.da.fe.2", th(R1(2.0, "L3")["fe"]["Da"]), F_R + " L3, D with pooled alpha 0.7, 2.0 dB"); put("rep3.r.fe.2", th(R1(2.0, "L3")["fe"]["R"]), F_R + " L3, R, 2.0 dB")
assert all(R1(1.5, g)["R_T4_vs_Ds_T5"]["fe_a"] <= R1(1.5, g)["R_T4_vs_Ds_T5"]["fe_b"] or R1(1.5, g)["R_T4_vs_Ds_T5"]["p"] > 0.05 for g in RUNS)   # one more attempt cancels it

# ------------------------------------------------------------------ numbers: gates (P4) and SCL on the same frames
G4 = lambda s, g: P4(s)["P4_gates"][g]
for n_ in ("H_n<0.5", "H_n<1", "H_n<2"):                                    # count gates: the 99 % rule fires on every frame
    assert PREP["gates"][n_]["val_activation"] == 1.0
put("gate.hr.tau", f"{P4(2.0)['tau_r']:.2f}", F_A4 + " tau_r (EXP-023 prepare, validation only)")
qa = [G4(s, "Ha")["Da"]["vs_L0_same_rule_T4"] for s in SNRS]
put("gate.ha.maxdiff", max(abs(q["fe_a"] - q["fe_b"]) for q in qa), F_A4 + " P4_gates.Ha.Da.vs_L0_same_rule_T4, max |Δ errors|")
put("gate.ha.minp", pval(min(q["p"] for q in qa)), F_A4 + " smallest exact McNemar p, four SNRs"); put("gate.ha.minholm", pval(min(q["p_holm"] for q in qa)), F_A4 + " smallest Holm-adjusted p")
assert min(q["p_holm"] for q in qa) > 0.05
put("gate.hr.maxdiff", max(abs(G4(s, "Hr")["Da"]["fe"] - G4(s, "L0")["Da"]["fe"]) for s in SNRS), F_A4 + " P4_gates.Hr.Da.fe against L0, max |Δ errors| over the four SNRs (T=4)")
put("gate.hr.maxda", f"{max(abs(G4(s, 'Hr')['activation'] - G4(s, 'L0')['activation']) for s in SNRS):.2f}", F_A4 + " P4_gates.Hr.activation against L0, max |Δ a| over the four SNRs")
qh = [G4(s, "Hr")["Da"]["vs_L0_same_rule_T4"] for s in SNRS]
put("gate.hr.minp", pval(min(q["p"] for q in qh)), F_A4 + " P4_gates.Hr.Da.vs_L0_same_rule_T4, smallest exact McNemar p over the four SNRs"); assert min(q["p"] for q in qh) > 0.05
for s in SNRS:
    put(f"gate.hr.a.{sk(s)}", f"{G4(s, 'Hr')['activation']:.3f}", F_A4 + f" points[{s:g}].P4_gates.Hr.activation")
for s in SNRS:
    sc2 = P4(s)["scl2"]; assert sc2["frames"] == P4(s)["frames"]
    put(f"scl2.{sk(s)}.fe", th(sc2["fe"]), F_A4 + f" points[{s:g}].scl2 ({sc2['file']})")


def vs(s, gate, rule, T):
    q = G4(s, gate)[rule][f"vs_scl2_T{T}"]; return q, P4(s)["scl2"]["fe"]


q, f2 = vs(2.0, "L0", "R", 4); put("scl2.2.vs.nn.t4.p", pval(q["p"]), F_A4 + " P4_gates.L0.R.vs_scl2_T4"); assert q["fe_gated"] > f2 and cf(2.0, "nn2") > scl_cf(2) and cf(2.0, "dscf_a") > scl_cf(2)
for T in (4, 8):
    q, f2 = vs(2.0, "Hr", "Da", T); k = f"h.dt.2.t{T}"; src = F_A4 + f" points[2].P4_gates.Hr.Da.vs_scl2_T{T}"
    put(k + ".cf", f"{q['C_f_gated']:.2f}", src); put(k + ".absdelta", pct(abs(rel(q["fe_gated"], f2)), 1), src); put(k + ".p", pval(q["p"]), src)
assert vs(2.0, "Hr", "Da", 4)[0]["fe_gated"] > f2 > vs(2.0, "Hr", "Da", 8)[0]["fe_gated"] and vs(2.0, "Hr", "Da", 4)[0]["p"] < 0.05 and vs(2.0, "Hr", "Da", 8)[0]["p"] < 0.05
q, f15 = vs(1.5, "L0", "R", 8); src = F_A4 + " points[1.5].P4_gates.L0.R.vs_scl2_T8"
put("scl2.1p5.vs.nn.t8.fe", th(q["fe_gated"]), src); put("scl2.1p5.vs.nn.t8.p", pval(q["p"]), src); put("scl2.1p5.vs.nn.t8.cf", f"{q['C_f_gated']:.2f}", src)
qh8 = vs(1.5, "Hr", "R", 8)[0]; c8 = CGH["points"]["1.5"]["Hr"]["C_f_T"]["8"]; assert abs(c8["as_in_exp024"] - qh8["C_f_gated"]) < 1e-9 and qh8["p"] > 0.05
c8b = CGH2["points"]["1.5"]["Hr"]["C_f_T"]["8"]; assert abs(c8b["with_frame_statistics"] - c8["with_frame_statistics"]) < 1e-12
put("h.nn.1p5.t8.cf", f"{c8b['with_frame_statistics_and_pool_selection']:.2f}", F_CGH2 + " points[1.5].Hr.C_f_T[8].with_frame_statistics_and_pool_selection")
put("h.nn.1p5.t8.p", pval(qh8["p"]), F_A4 + " points[1.5].P4_gates.Hr.R.vs_scl2_T8"); put("h.nn.1p5.t8.fe", th(qh8["fe_gated"]), F_A4 + " points[1.5].P4_gates.Hr.R.vs_scl2_T8")
for g in ("L0", "Ha", "Hr"):                                                 # at 1.5 dB nothing else reaches SCL-2
    for ru in ("D0.3", "Da", "Ds", "R"):
        for T in (2, 4, 8):
            qq = G4(1.5, g)[ru][f"vs_scl2_T{T}"]
            assert qq["fe_gated"] > f15 and (qq["p"] < 0.05 or (ru == "R" and T == 8)), (g, ru, T)
for s in (2.5, 3.0):
    q, f2 = vs(s, "Hr", "D0.3", 4); k = f"h.d3.{sk(s)}.t4"; src = F_A4 + f" points[{s:g}].P4_gates.Hr.D0.3.vs_scl2_T4"
    put(k + ".fe", th(q["fe_gated"]), src); put(k + ".p", pval(q["p"]), src); put(k + ".cf", f"{q['C_f_gated']:.2f}", src)
    put(k + ".saving", f"{100 * (1 - q['C_f_gated'] / scl_cf(2)):.0f}", src + " 1 − C_f / C_f(SCL-2)"); assert q["p"] > 0.05
SCL4 = {}
for s in SNRS:
    d = ana["points"][f"{s:g}"].get("scl_same_frames", {}).get("L4")
    if d is not None:
        SCL4[s] = d; put(f"scl4.{sk(s)}.fe", th(d["fe"]), f"regime_study/analysis_N1024_K512_{TAG}.json scl_same_frames[L4] at {s:g} dB")
xe = XS["external_minsum"]; xi = XS["exact_identity"]; F_X = f"external_xcheck/scl_xcheck_{TAG4}.json"
assert xe["frames_with_any_mismatch"] == 0 and xe["bit_mismatches"] == 0 and XS["selftest"] == "SELFTEST OK"
assert {r["L"] for r in xe["runs"]} == {2, 4}
put("xs.frames", th(xe["frames"]), F_X + " external_minsum.frames"); put("xi.paths", sci(xi["paths"], 1), F_X + " exact_identity.paths"); put("xi.dev", sci(xi["max_abs_dev"], 1), F_X + " exact_identity.max_abs_dev")
put("xi.frames", th(xi["frames"]), F_X + " exact_identity.frames"); put("xi.dis", xi["argmin_disagreements"], F_X + " exact_identity.argmin_disagreements (float32 near-ties)")
assert 0 < xi["argmin_disagreements"] <= 3                                   # the text says "all but N of M frames"

# ------------------------------------------------------------------ extra codes (EXP-021, unchanged)
XC = {}
for (N, K) in EXTRA:
    rows = rd(RS / f"N{N}_K{K}_{TAG}.csv"); pp = rd(RS / f"N{N}_K{K}_{TAG}_pairs.csv"); g = js(RS / "models" / f"N{N}_K{K}" / "gate.json")
    XC[(N, K)] = (rows, pp, g)
    c = f"x{N}k{K}"; src = f"regime_study/N{N}_K{K}_{TAG}.csv"
    put(f"{c}.alpha", f"{g['alpha_tuned']:g}", f"regime_study/models/N{N}_K{K}/gate.json")
    for s, _ in g["test_grid"]:
        if not any(abs(float(r["snr"]) - s) < 1e-9 for r in rows):
            continue
        tagk = {g["design_ebn0_db"] - 0.5: "lo", g["design_ebn0_db"]: "de", g["design_ebn0_db"] + 0.5: "hi", g["design_ebn0_db"] + 1.0: "hh"}[s]
        r3, rt, rn = row(s, "dscf", 4, rows), row(s, "dscf_a", 4, rows), row(s, "nn2", 4, rows)
        put(f"{c}.{tagk}.delta.nn.dt", pct(rel(int(rn["fe_end"]), int(rt["fe_end"])), 1, True), src + f" {s:g} dB T=4")
        q = pr(s, "dscf_a|nn2", 4, 4, pp)
        put(f"{c}.{tagk}.p.nn.dt", pval(float(q["mcnemar_exact_p"])), src.replace(".csv", "_pairs.csv"))
        put(f"{c}.{tagk}.floorshare.nn", f"{100 * int(rn['floor']) / int(rn['fe_end']):.0f}", src)

for k in [k for k in V if k.endswith(".t4.delta") and (k.startswith("eqt.") or k.startswith("eqb."))]:
    put("abs." + k[:-len(".t4.delta")], V[k][0].lstrip("+-"), V[k][1] + " (absolute value)")

g8 = lambda name: next(r for r in rd(RES / "selective_v2" / name) if int(r["N"]) == 1024 and int(r["T"]) == 4)
put("f32.fer", sci(float(g8("selective_v2_nn2.csv")["fer_end"])), "selective_v2/selective_v2_nn2.csv (stream 71001)")
put("int8.fer", sci(float(g8("selective_v2_nn2_int8.csv")["fer_end"])), "selective_v2/selective_v2_nn2_int8.csv")
sw128 = lambda s, m: next(r for r in sweep if int(r["N"]) == 128 and float(r["snr"]) == s and r["method"] == m and int(r["T"]) == 4)
p128 = [(sw128(s, "dscf"), sw128(s, "nn2")) for s in (1.5, 2.0, 2.5, 3.0, 3.5)]
md = max(abs(1 - float(n["fer_end"]) / float(d["fer_end"])) for d, n in p128)
assert md <= 0.0301
put("n128.maxdiff", "3", f"selective_v2/selective_sweep.csv N=128 (max |ΔFER|/FER = {100 * md:.2f} %)")
pen = [100 * (float(n["cost_multiplier"]) / float(d["cost_multiplier"]) - 1) for d, n in p128]
put("n128.pen.lo", f"{min(pen):.0f}", "selective_v2/selective_sweep.csv N=128, C_m penalty")
put("n128.pen.hi", f"{max(pen):.0f}", "selective_v2/selective_sweep.csv N=128, C_m penalty")

# (1024,768): per-SNR validation optimum of alpha and the run with it
av = js(RS / f"alpha_validation_by_snr_N1024_K768_{TAG}.json"); g768 = js(RS / "models" / "N1024_K768" / "gate.json"); de = g768["design_ebn0_db"]
put("x1024k768.alpha.snr.de", f"{av['by_snr'][f'{de:g}']['best_alpha']:g}", f"regime_study/alpha_validation_by_snr_N1024_K768_{TAG}.json")
ra = rd(RS / f"N1024_K768_{TAG}_a05.csv"); rap = rd(RS / f"N1024_K768_{TAG}_a05_pairs.csv")
r5, rn = row(de, "dscf_a", 4, ra), row(de, "nn2", 4, ra)
assert abs(float(r5["alpha"]) - av["by_snr"][f"{de:g}"]["best_alpha"]) < 1e-9
assert int(rn["fe_end"]) == int(row(de, "nn2", 4, XC[(1024, 768)][0])["fe_end"])          # same frames as the main run
F5 = f"regime_study/N1024_K768_{TAG}_a05.csv"
put("x1024k768.a05.fe.dt", th(r5["fe_end"]), F5); put("x1024k768.a05.fe.nn", th(rn["fe_end"]), F5)
q = pr(de, "dscf_a|nn2", 4, 4, rap); d768 = rel(int(rn["fe_end"]), int(r5["fe_end"]))
put("x1024k768.a05.absdelta", pct(abs(d768), 1), F5.replace(".csv", "_pairs.csv")); put("x1024k768.a05.p", pval(float(q["mcnemar_exact_p"])), F5.replace(".csv", "_pairs.csv"))

# (512,256) and (1024,256): is the pooled alpha also the validation optimum of the DESIGN SNR? (EXP-024 addendum, 01/12/2026;
# validation data only; sha256 of the addendum 85cdca64b78b9941...). For (512,256) it is, so the EXP-021 comparison already uses
# the SNR-matched scalar. For (1024,256) the optimum is 0.4 against a pooled 0.5: one extra run of the same 100 000 test frames.
TAG4 = "20261201"
av5 = js(RS / f"alpha_validation_by_snr_N512_K256_{TAG4}.json"); g5 = XC[(512, 256)][2]
assert abs(av5["pooled_best_alpha"] - g5["alpha_tuned"]) < 1e-9 and abs(av5["by_snr"][f"{g5['design_ebn0_db']:g}"]["best_alpha"] - g5["alpha_tuned"]) < 1e-9
av2 = js(RS / f"alpha_validation_by_snr_N1024_K256_{TAG4}.json"); g2 = XC[(1024, 256)][2]; de2 = g2["design_ebn0_db"]
a2 = av2["by_snr"][f"{de2:g}"]["best_alpha"]; assert abs(av2["pooled_best_alpha"] - g2["alpha_tuned"]) < 1e-9 and abs(a2 - g2["alpha_tuned"]) > 1e-9
F4 = f"regime_study/N1024_K256_{TAG4}_a04.csv"; rb = rd(RS / f"N1024_K256_{TAG4}_a04.csv"); rbp = rd(RS / f"N1024_K256_{TAG4}_a04_pairs.csv")
r4, rn4, r34 = row(de2, "dscf_a", 4, rb), row(de2, "nn2", 4, rb), row(de2, "dscf", 4, rb)
assert abs(float(r4["alpha"]) - a2) < 1e-9
for m_, r_ in (("nn2", rn4), ("dscf", r34)):                    # same frames, same gate, same ranker as the EXP-021 run
    assert int(r_["fe_end"]) == int(row(de2, m_, 4, XC[(1024, 256)][0])["fe_end"]), m_
put("x1024k256.alpha.snr.de", f"{a2:g}", f"regime_study/alpha_validation_by_snr_N1024_K256_{TAG4}.json")
q = pr(de2, "dscf_a|nn2", 4, 4, rbp); d256 = rel(int(rn4["fe_end"]), int(r4["fe_end"]))
put("x1024k256.a04.delta", pct(d256, 1, True), F4 + f" {de2:g} dB T=4 (alpha = {a2:g})"); put("x1024k256.a04.p", pval(float(q["mcnemar_exact_p"])), F4.replace(".csv", "_pairs.csv"))
put("x1024k256.a04.fe.dt", th(r4["fe_end"]), F4); put("x1024k256.a04.fe.nn", th(rn4["fe_end"]), F4)

lo = [abs(float(V["eqt.nn.dt.1p5.t4.delta"][0]))] + [abs(float(V[f"x{N}k{K}.lo.delta.nn.dt"][0])) for (N, K) in EXTRA]
assert all(float(V[k][0]) < 0 for k in ["eqt.nn.dt.1p5.t4.delta"] + [f"x{N}k{K}.lo.delta.nn.dt" for (N, K) in EXTRA])
put("codes.lo.min", f"{min(lo):.1f}", "smallest equal-T advantage of the ranker over tuned DSCF half a dB below the design point, four codes")
put("codes.lo.max", f"{max(lo):.1f}", "largest such advantage, four codes")
fs = [float(V["floorshare.nn.2"][0])] + [float(V[f"x{N}k{K}.de.floorshare.nn"][0]) for (N, K) in EXTRA]
put("codes.floor.min", f"{min(fs):.0f}", "smallest floor share of the ranker's errors at the design point, four codes")
put("codes.floor.max", f"{max(fs):.0f}", "largest floor share at the design point, four codes")
# ranker against the SNR-matched scalar at the design point: four codes (one run each) and the four training runs of (1024,512)
dsg = d2 + [float(V["x512k256.de.delta.nn.dt"][0]) / 100, d256, d768]          # every entry now uses the design-SNR validation optimum
assert min(dsg) < 0 < max(dsg)
put("de.lo", pct(abs(min(dsg)), 1), "largest FER advantage of the ranker over the SNR-matched DSCF rule at the design point (four codes, four training runs), equal T")
put("de.hi", pct(max(dsg), 1), "largest FER disadvantage of the ranker against the SNR-matched DSCF rule at the design point (four codes, four training runs), equal T")
chk5 = [pr(1.5, "dscf_a|nn2", 5, 4)] + [pr(XC[k][2]["design_ebn0_db"] - 0.5, "dscf_a|nn2", 5, 4, XC[k][1]) for k in EXTRA]
assert all(int(q["fe_a"]) <= int(q["fe_b"]) or float(q["mcnemar_exact_p"]) > 0.05 for q in chk5)   # one more DSCF attempt cancels it, every code

# ================================================================== v7.7: numbers needed by the diagram and the captions
NS = 1024 / S
put("cost.pass.sc", f"{1 + NS:.2f}", "1 + N/S: one SC pass with its N path-metric updates")
put("cost.retry.sc", f"{4 * (1 + NS):.2f}", "T(1 + N/S) with T = 4")
put("cost.pd.sc", f"{PD / S:.2f}", F_CUW + " P_D_T4 / S"); put("cost.pr.sc", f"{PRk / S:.2f}", F_CUW + " P_R_T4 / S")
put("cost.base.h", f"{1 + NS + GH / S:.2f}", "1 + N/S + K/S  (gate H, a = 0)")
cfl = lambda a_, G_, P_: (1 + 4 * a_) * (1 + NS) + (G_ + a_ * P_) / S          # Eq. (4) with T = 4
for s in SNRS:                                               # Eq. (4) reproduces the stored counts of both gates and both rule families
    for gk, G_ in (("L0", G), ("Ha", GH)):
        for ru, P_ in (("Da", PD), ("D0.3", PD), ("R", PRk)):
            r = vrow(s, gk, ru); assert abs(cfl(float(r["activation_rate"]), G_, P_) - float(r["C_f"])) < 1e-9, (s, gk, ru)
for kk, (G_, P_) in (("L12_D", (G, PD)), ("L12_R", (G, PRk)), ("H_D", (GH, PD)), ("H_R", (GH, PRH))):
    assert abs(cfl(be[kk], G_, P_) - scl_cf(2)) < 1e-9, kk                   # the break-even rates are the crossings with SCL-2
    assert abs(cfl(bl[kk], G_, P_) - SCL2L) < 1e-9, kk                       # v7.9: and with the late-start count of SCL-2

from scipy.stats import beta as _beta


def cp(k, n, lvl=0.95):
    """Clopper-Pearson interval of k errors in n frames."""
    lo = 0.0 if k == 0 else _beta.ppf((1 - lvl) / 2, k, n - k + 1); hi = 1.0 if k == n else _beta.ppf(1 - (1 - lvl) / 2, k + 1, n - k)
    return float(lo), float(hi)


for s in SNRS:                                               # the stored interval of the ranker is this interval
    r = row(s, "nn2"); lo, hi = cp(int(r["fe_end"]), int(r["frames"]))
    assert abs(lo - float(r["fer_end_lo"])) < 1e-9 and abs(hi - float(r["fer_end_hi"])) < 1e-9

# ================================================================== v7.7: numbers asked for by the comments on v7.4
tb = AUD["audit"]["train"]["by_snr"]; kept = sum(v["correct_frames_kept"] for v in tb.values()); simc = sum(v["frames_simulated"] - v["error_frames"] for v in tb.values())
assert sum(v["error_frames"] for v in tb.values()) == tot
assert all(abs(v["correct_weight"] - (v["frames_simulated"] - v["error_frames"]) / v["correct_frames_kept"]) < 1e-3 for v in tb.values())     # weight = inverse sampling fraction
put("train.fe.total", th(tot), F_AUD + " train.total.error_frames"); put("train.kept.correct", th(kept), F_AUD + " sum of correct_frames_kept")
put("train.sim.correct", th(simc), F_AUD + " sum of frames_simulated − error_frames"); put("train.kept.pct", f"{100 * kept / simc:.1f}", F_AUD + " kept / simulated correct frames")
assert abs(MV["pos_weight"] - simc / tot) < 1e-3 and MV["params"] == 13
put("gate.posw", f"{MV['pos_weight']:.1f}", "failure_detector/metrics_val.json lr_N1024.pos_weight (weighted correct frames / failures)")
import numpy as _np
qg = _np.load(RES / "quantization" / "lr_int8_N1024.npz"); qr_ = _np.load(RES / "quantization" / "corrector_v2_int8_N1024.npz"); q8 = QR["rows"]["int8"]
nw = int(qg["qW"].size + qr_["qW1"].size + qr_["qW2"].size); nc = 1 + int(qr_["s_x"].size + qr_["b1f"].size + 4)
assert q8["det_memory_bytes"] == qg["qW"].size + 4 and q8["ranker_memory_bytes"] == qr_["qW1"].size + qr_["qW2"].size + 4 * (qr_["s_x"].size + qr_["b1f"].size + 4)
assert nw + 4 * nc == q8["det_memory_bytes"] + q8["ranker_memory_bytes"] == 432 and int(qg["bits"]) == int(qr_["bits"]) == 8
put("q.bytes", nw + 4 * nc, "quantization/quant_report.json N1024.rows.int8: det_memory_bytes + ranker_memory_bytes")
put("q.weights", nw, "quantization/*_int8_N1024.npz: 12 + 240 + 24 one-byte weights"); put("q.consts", nc, "gate threshold; 10 input scales, 24 biases and 4 scale constants of the ranker; four bytes each")
F_TIE = f"external_xcheck/scl_tie_diagnosis_{TAG7}.json"; F_DPM = f"external_xcheck/scl2_double_pm_{TAG7}.json"
ts = TIE["summary"]; cases = [c_ for v in ts["disagreeing_frames"].values() for c_ in v]
assert ts["decodings"] == xi["frames"] and ts["variants"]["f32_f32"]["argmin_disagreements"] == xi["argmin_disagreements"] == len(cases) == 2
assert len({c_["frame_index"] for c_ in cases}) == 1 and all(c_["pm_gap_float32"] == c_["float32_ulp_at_pm"] for c_ in cases)   # one frame; PMs one unit in the last place apart
assert ts["variants"]["f32_f64"]["argmin_disagreements"] == ts["variants"]["f64_f64"]["argmin_disagreements"] == 0
assert ts["comparisons"]["surviving_set_differs_f32f32_vs_f64f64"] == 0 and all(c_["channel_metric_gap"] < xi["max_abs_dev"] for c_ in cases)
put("xt.gap", sci(cases[0]["channel_metric_gap"], 1), F_TIE + " channel_metric_gap of the disagreeing frame")
assert all(DPM["points"][f"{s:g}"]["frame_errors_float32_pm"] == P4(s)["scl2"]["fe"] and DPM["points"][f"{s:g}"]["frames"] == P4(s)["frames"] for s in SNRS)
put("xd.maxchange", DPM["max_abs_change_of_error_count"], F_DPM + " largest |Δ errors| of SCL-2 over the four operating points with double-precision PMs")
put("xd.frames.diff", DPM["frames_with_different_outcome"], F_DPM + " frames whose SCL-2 outcome changes, of " + th(DPM["frames"]))
ms_ = MLM["summary"]; assert ms_["margin_nonpositive"] == 0 and ms_["first_pass_vs_transmitted_within_tol"] == 0
put("ml.margin.min", sci(ms_["smallest_margin"], 1), f"review_checks/ml_margin_{TAG7}.json summary.smallest_margin")
assert all(R1(2.0, g)["eqT_R_vs_Ds"]["rel_diff"] > 0 or R1(2.0, g)["eqT_R_vs_Ds"]["p"] > 0.05 for g in RUNS)       # "no statistically significant improvement at 2.0 dB"

# ================================================================== tables
def w(name, lines):
    return name, "\n".join(lines) + "\n"


FILES = []

AS = {s: REPA[0]["by_snr"][f"{s:g}"]["best_alpha"] for s in SNRS}             # v7.8: alpha of D_s (run of the paper), validation data only
assert [AS[s] for s in SNRS] == [0.7, 0.5, 0.3, 0.3] and AS[2.0] == AT
# ---- Table I. v7.9: FER (mantissa, with the unit of the row) instead of error counts, because SCL-4 at 2.0 dB has another number of frames.
# Gate H is the validation threshold (records "Hr").
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
UNIT1 = {1.5: 1, 2.0: 2, 2.5: 3, 3.0: 4}                                    # FER of the row is the printed value times 10^-u


def mant(k, n, u):
    """k errors in n frames in units of 10^-u, three significant digits, rounded half up on the exact fraction."""
    x = Fraction(int(k) * 10 ** u, int(n)); assert Fraction(1, 2) <= x < 100, (k, n, u)
    return str((Decimal(x.numerator) / Decimal(x.denominator)).quantize(Decimal(10) ** -(2 if x < 10 else 1), rounding=ROUND_HALF_UP))


L = [r"\begin{table}[t]", r"\centering",
     r"\caption{FER at the operating points of $(1024,512)$ with $T=4$ on the development stream, in the unit of each row. "
     r"$a$: activation rate. $\mathcal D_{\mathrm s}$: $\alpha$ per SNR (" + ", ".join(f"${AS[s]:g}$" for s in SNRS) + r"). All other parameters are the same at all SNRs. "
     r"SCL-$L$: without CRC. $^\dagger$First $50\,000$ frames. N/A: not simulated.}",
     r"\label{tab:points}", r"\footnotesize\setlength{\tabcolsep}{1.9pt}",
     r"\begin{tabular}{@{}l r c r c rrr c r rr@{}}", r"\toprule",
     r"SNR & Frames & & & \multicolumn{4}{c}{Logistic gate} & \multicolumn{2}{c}{Gate $\mathcal H$} & \multicolumn{2}{c}{SCL-$L$} \\",
     r"\cmidrule(lr){5-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}",
     r"(dB) & ($10^3$) & Unit & SC & $a$ & $\mathcal D_{0.3}$ & $\mathcal D_{\mathrm s}$ & $\mathcal R$ & $a$ & $\mathcal D_{\mathrm s}$ & $L{=}2$ & $L{=}4$ \\", r"\midrule"]
T1 = {}
for s in SNRS:
    p = meta["points"][f"{s:g}"]; d3, dt, nn = row(s, "dscf"), row(s, "dscf_a"), row(s, "nn2"); l0, hr = G4(s, "L0"), G4(s, "Hr")
    assert l0["Da"]["fe"] == int(dt["fe_end"]) and abs(l0["activation"] - p["activation_rate"]) < 1e-12 and abs(hr["tau"] - P4(2.0)["tau_r"]) < 1e-12 and p["frames"] % 1000 == 0
    d = SCL4.get(s); n = p["frames"]; u = UNIT1[s]
    if d is None:
        c4 = "N/A"
    else:
        assert d["frames"] in (n, 50000); c4 = mant(d["fe"], d["frames"], u) + ("" if d["frames"] == n else r"$^{\dagger}$")
    # D_s is the same decoder as D_alpha* where the two alphas coincide (2.0 dB) and as D_0.3 where alpha_s = 0.3 (2.5 and 3.0 dB)
    assert l0["Ds"]["fe"] == (l0["Da"]["fe"] if AS[s] == AT else l0["D0.3"]["fe"] if AS[s] == 0.3 else l0["Ds"]["fe"]) and (AS[s] in (AT, 0.3) or s == 1.5)
    assert hr["Ds"]["fe"] == (hr["Da"]["fe"] if AS[s] == AT else hr["D0.3"]["fe"] if AS[s] == 0.3 else hr["Ds"]["fe"])
    T1[s] = dict(frames=n, a=p["activation_rate"], sc=p["frame_errors_sc"], d3=int(d3["fe_end"]), dt=int(dt["fe_end"]), nn=int(nn["fe_end"]),
                 ds=l0["Ds"]["fe"], hs=hr["Ds"]["fe"],
                 h=hr["Da"]["fe"], ah=hr["activation"], scl2=P4(s)["scl2"]["fe"], scl4=None if d is None else (d["fe"], d["frames"]), floor=p["floor"])
    L.append(f"{s:.1f} & {n // 1000} & $10^{{-{u}}}$ & {mant(p['frame_errors_sc'], n, u)} & {p['activation_rate']:.3f} & {mant(d3['fe_end'], n, u)} & {mant(l0['Ds']['fe'], n, u)} & "
             f"{mant(nn['fe_end'], n, u)} & {hr['activation']:.3f} & {mant(hr['Ds']['fe'], n, u)} & {mant(P4(s)['scl2']['fe'], n, u)} & {c4}" + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
FILES.append(w("table1_v711.tex", L))
assert min(min(v["d3"], v["ds"], v["nn"], v["hs"], v["scl2"], v["floor"]) for v in T1.values()) >= 100      # "no entry has fewer than 100 frame errors"
put("fig.minerr", min(min(v["d3"], v["dt"], v["nn"], v["h"], v["scl2"], v["floor"], v["sc"]) for v in T1.values()), "smallest error count behind any point of Fig. 3(a) and Table I")

# ---- Table II  (formulas)
sl = {L_: {i["item"]: i["ops"] for i in C["scl"][f"L{L_}"]} for L_ in (2, 4)}
sclv = lambda key: f"{th(next(v for k, v in sl[2].items() if key in k))} / {th(next(v for k, v in sl[4].items() if key in k))}"
selfin = lambda L_: next(v for k, v in sl[L_].items() if "keep L" in k) + next(v for k, v in sl[L_].items() if "final" in k)
pa = {r: {i["item"]: i["ops"] for i in C["per_activation_T4"][r]} for r in ("D", "R")}
feat = sum(v for k, v in pa["R"].items() if "full sort" in k or "pool merge" in k or "candidate features" in k)
net = sum(v for k, v in pa["R"].items() if "network" in k or "ReLU" in k)
selR = sum(v for k, v in pa["R"].items() if "select the T best" in k or "output" in k)
selD = sum(v for k, v in pa["D"].items() if "select the T smallest" in k or "output" in k)
met = sum(v for k, v in pa["D"].items() if k.startswith("metric"))
assert met + selD == PD and met + feat + net + selR == PRk and met == 3 * 512 - 1 and feat == 4097 + 48 + 99 and net == 8448 + 768
srt_ = next(v for k, v in pa["R"].items() if "full sort" in k); pool_ = next(v for k, v in pa["R"].items() if "pool merge" in k)
inp_ = sum(v for k, v in pa["R"].items() if "candidate features" in k); assert (srt_, pool_, inp_) == (4097, 48, 99)
assert [r_["ops"] for r_ in CGH["constants_of_the_row_sort_pool_features"]["rows"]] == [48, 66, 33]
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Operations of each component for $(1024,512)$ and $T=4$, with "
     r"$\mathrm{sort}(n)=n\lceil\log_2 n\rceil-2^{\lceil\log_2 n\rceil}+1$ and $\mathrm{sel}(n,m)=(n-1)+(m-1)\lceil\log_2 n\rceil$ comparisons. "
     r"A value divided by $S=" + th(S) + r"$ is a count in SPE.}",
     r"\label{tab:cost}", r"\footnotesize\setlength{\tabcolsep}{2pt}",
     r"\begin{tabular}{@{}llr@{}}", r"\toprule",
     r"Component & Operations & Value \\", r"\midrule",
     r"\multicolumn{3}{@{}l}{\emph{Every frame, logistic gate}} \\",
     r"\enspace minima, sums, counts & $5K+2N-4$ & " + th(stream) + r" \\",
     r"\enspace standard deviation & $2K+3$ & " + th(std) + r" \\",
     r"\enspace quantiles, inner product, threshold & $\mathrm{sel}(K,\tfrac K2{+}1)+4+13$ & " + th(quant + dot) + r" \\",
     r"\multicolumn{2}{@{}l}{\emph{Every frame, gate $\mathcal H$:} minimum and threshold, $K$} & " + th(GH) + r" \\",
     r"\multicolumn{3}{@{}l}{\emph{Every activation}} \\",
     r"\enspace DSCF metric & $3K-1$ & " + th(met) + r" \\",
     r"\enspace DSCF rules: choose $T$, compare PMs & $\mathrm{sel}(K,T)+T$ & " + th(selD) + r" \\",
     r"\enspace $\mathcal R$: sort $M_{0.3}$ & $\mathrm{sort}(K)$ & " + th(srt_) + r" \\",
     r"\enspace $\mathcal R$: pool and inputs & $8\lceil\log_2 32\rceil+8+66+33$ & " + str(pool_ + inp_) + r" \\",
     r"\enspace $\mathcal R$: network MACs and activations & $32{\cdot}264+32{\cdot}24$ & " + th(net) + r" \\",
     r"\enspace $\mathcal R$: choose $T$, compare PMs & $\mathrm{sel}(32,T)+T$ & " + th(selR) + r" \\",
     r"\enspace $\mathcal R$ with gate $\mathcal H$: mean, count & $2K-1$ & " + th(PRH1 - PRk) + r" \\",
     r"\enspace $\mathcal R$ with gate $\mathcal H$: $32$ smallest $|\Lambda_i|$ & $\mathrm{sel}(K,32)$ & " + th(POOLSEL) + r" \\",
     r"\bottomrule", r"\end{tabular}", r"\end{table}"]
FILES.append(w("table2_v711.tex", L))

# ================================================================== v7.8: new numbers
F_E26 = "ranker_per_snr/analysis_20261206.json"; E26 = js(RES / "ranker_per_snr" / "analysis_20261206.json")
assert E26["integrity"] == dict(E26["integrity"], rows_compared=96, mismatches=0) and E26["outcome"]["verdict"] == "K1" and E26["outcome"]["significantly_lower_at_equal_Cf"] == []
assert E26["protocol_sha256"] == (RES / "ranker_per_snr" / "PROTOCOL_EXP026_20261206.sha256").read_text(encoding="utf-8").split()[0]
F_E23 = "gate_control/analysis_B_20261129.json"; E23 = js(RES / "gate_control" / "analysis_B_20261129.json")
for s in SNRS:
    put(f"alpha.s.{sk(s)}", f"{AS[s]:g}", "review_checks/models/rep0/alpha_by_snr.json by_snr best_alpha (validation frames)")
    put(f"fe.ds.{sk(s)}.t4", th(T1[s]["ds"]), F_A4 + " P4_gates L0 Ds fe (T = 4)")
per3 = [REPA[r]["by_snr"]["3"]["best_alpha"] for r in (0, 1, 2, 3)]; assert set(per3) == {0.2, 0.3}          # "0.2 or 0.3 at 3.0 dB"
# ---- EXP-026: the ranker retrained for each SNR (three training runs per SNR, gate of the paper), against D_s on the frames of Table I
S3 = (1.5, 2.0, 2.5); M26 = lambda s, j: E26["points"][f"{s:g}"]["matched"][str(j)]
for s in S3:
    pt_ = E26["points"][f"{s:g}"]; assert pt_["fe_T4"]["Ds"] == T1[s]["ds"] and pt_["fe_T4"]["R"] == T1[s]["nn"] and pt_["alpha_s"] == AS[s] and pt_["frames"] == T1[s]["frames"]
eT = {s: [M26(s, j)["eqT_vs_Ds"]["rel_diff"] for j in range(3)] for s in S3}; pT = {s: [M26(s, j)["eqT_vs_Ds"]["p"] for j in range(3)] for s in S3}
eC = {s: [M26(s, j)["eqCf_vs_Ds"]["rel_diff"] for j in range(3)] for s in S3}; pC = [M26(s, j)["eqCf_vs_Ds"]["p"] for s in S3 for j in range(3)]
assert max(eT[1.5]) < 0 and max(pT[1.5]) < 1e-6                                   # 1.5 dB: lower in each run, significant
assert max(eT[2.0]) < 0 and sorted(p < 0.05 for p in pT[2.0]) == [False, False, True]    # 2.0 dB: lower in each run, significant in ONE of three
assert min(eT[2.5]) > 0                                                          # 2.5 dB: higher in each run
assert min(min(v) for v in eC.values()) > 0 and max(pC) < 0.05 and max(E26["holm_E2_equal_expected_Cf"][k]["p_holm"] for k in E26["holm_E2_equal_expected_Cf"]) < 0.05
gj = [js(RES / "ranker_per_snr" / "models" / f"rep{10 * (j + 1) + (i + 1)}" / "gate.json") for j in range(3) for i in range(3)]
assert all(g_["protocol_sha256"] == E26["protocol_sha256"] and g_["ranker_train_frames"] >= 4087 for g_ in gj) and int(V["train.labelled"][0].replace("\\,", "")) == 4087
put("ps.runs", "three", F_E26 + " three independent training runs per SNR"); put("ps.cases", "nine", F_E26 + " 3 SNRs x 3 runs")
put("ps.labels.min", th(min(g_["ranker_train_frames"] for g_ in gj)), "ranker_per_snr/models/rep*/gate.json ranker_train_frames, min over the nine models")
put("ps.eqt.1p5.lo", pct(min(abs(x) for x in eT[1.5]), 1), F_E26 + " matched eqT_vs_Ds |rel_diff|, 1.5 dB, min over runs"); put("ps.eqt.1p5.hi", pct(max(abs(x) for x in eT[1.5]), 1), F_E26 + " same, max")
put("ps.eqt.2.lo", pct(min(abs(x) for x in eT[2.0]), 1), F_E26 + " matched eqT_vs_Ds |rel_diff|, 2.0 dB, min over runs"); put("ps.eqt.2.hi", pct(max(abs(x) for x in eT[2.0]), 1), F_E26 + " same, max")
put("ps.eqt.2p5.lo", pct(min(eT[2.5]), 1), F_E26 + " matched eqT_vs_Ds rel_diff, 2.5 dB, min over runs"); put("ps.eqt.2p5.hi", pct(max(eT[2.5]), 1), F_E26 + " same, max")
put("ps.eqcf.lo", pct(min(min(v) for v in eC.values()), 1), F_E26 + " matched eqCf_vs_Ds rel_diff, min over the nine cases"); put("ps.eqcf.hi", pct(max(max(v) for v in eC.values()), 1), F_E26 + " same, max")
# ranges over the pooled runs (EXP-024) AND the per-SNR runs (EXP-026), used by the abstract-level statements
lo15 = [abs(x) for x in d15l] + [abs(x) for x in eT[1.5]]
put("all.eqt.1p5.lo", pct(min(lo15), 1), "equal-T advantage of a ranker over D_s at 1.5 dB, min over four pooled and three per-SNR runs"); put("all.eqt.1p5.hi", pct(max(lo15), 1), "same, max")
d2all = d2 + eT[2.0]
put("all.eqt.2.lo", pct(abs(min(d2all)), 1), "largest equal-T advantage of a ranker over D_s at 2.0 dB (four pooled, three per-SNR runs)"); put("all.eqt.2.hi", pct(max(d2all), 1), "largest equal-T disadvantage, same runs")
assert min(d2all) < 0 < max(d2all)
c2all = c2 + eC[2.0]
put("all.eqb.2.lo", pct(min(c2all), 1), "smallest FER excess of a ranker over D_s at equal expected C_f, 2.0 dB (four pooled, three per-SNR runs)"); put("all.eqb.2.hi", pct(max(c2all), 1), "same, largest")
put("all.de.lo", pct(max(float(V["de.lo"][0]) / 100, abs(min(eT[2.0]))), 1), "largest equal-T advantage of a ranker over the SNR-matched DSCF rule at the design point: four codes, four pooled and three per-SNR runs")
# ---- EXP-023, confirmation stream 93001: gate H (validation threshold) with D_s, T = 4, against SCL-2 on the same frames
B23 = E23["points"]; q25 = B23["2.5"]["pairs"]["Q2|H_min|T4|SCL2"]; q30 = B23["3"]["pairs"]["Q2|H_min|T4|SCL2"]
t25 = B23["2.5"]["snr_threshold"]["H_min"]; t30 = B23["3"]["snr_threshold"]["H_min"]
assert E23["role"].startswith("stage 2: NEW stream 93001") and E23["ni_margin"] == 1.1 and all(B23[k_]["alphas"]["H_min"] == AS[float(k_)] for k_ in ("2.5", "3"))
assert E23["hstar"] == "H_min" and abs(PREP["gates"]["H_min"]["statistic_threshold"] - P4(2.0)["tau_r"]) < 1e-12      # the pooled validation threshold of Table I (same prepare file)
H2 = E23["holm_Q2_noninferiority"]; H4 = E23["holm_Q4_snr_threshold"]
assert H2["2.5|H_min"]["p_holm"] < 0.05 < H2["3|H_min"]["p_holm"] and q30["fe_a"] > q30["fe_b"] and q30["p"] < 0.05
assert max(H4[k_]["p_holm"] for k_ in H4) < 0.05 and t25["vs_scl2"]["fe_a"] < t25["vs_scl2"]["fe_b"] and t30["vs_scl2"]["fe_a"] < t30["vs_scl2"]["fe_b"]
put("conf.frames.2p5", th(B23["2.5"]["frames"]), F_E23 + " points 2.5 frames"); put("conf.frames.3", th(B23["3"]["frames"]), F_E23 + " points 3 frames")
put("conf.h.2p5.fe", th(q25["fe_a"]), F_E23 + " Q2|H_min|T4|SCL2 fe_a, 2.5 dB"); put("conf.scl.2p5.fe", th(q25["fe_b"]), F_E23 + " same pair, fe_b (SCL-2)")
put("conf.h.3.fe", th(q30["fe_a"]), F_E23 + " Q2|H_min|T4|SCL2 fe_a, 3.0 dB"); put("conf.scl.3.fe", th(q30["fe_b"]), F_E23 + " same pair, fe_b (SCL-2)")
put("conf.h.3.p", f"{q30['p']:.3f}", F_E23 + " same pair, exact McNemar p (two-sided)"); put("conf.margin", f"{E23['ni_margin']:.2f}", F_E23 + " ni_margin (risk ratio)")
put("conf.ts.2p5.fe", th(t25["fe"]), F_E23 + " snr_threshold H_min fe, 2.5 dB"); put("conf.ts.3.fe", th(t30["fe"]), F_E23 + " snr_threshold H_min fe, 3.0 dB")
put("conf.ts.2p5.p", pval(t25["vs_scl2"]["p"]), F_E23 + " snr_threshold H_min vs_scl2 p, 2.5 dB"); put("conf.ts.3.p", f"{t30['vs_scl2']['p']:.3f}", F_E23 + " same, 3.0 dB")
put("conf.ts.2p5.saving", f"{100 * (1 - t25['C_f'] / E23['scl2_C_f']):.0f}", F_E23 + " 1 - C_f / C_f(SCL-2), per-SNR threshold, 2.5 dB")
put("conf.ts.3.saving", f"{100 * (1 - t30['C_f'] / E23['scl2_C_f']):.0f}", F_E23 + " same, 3.0 dB")
assert abs(E23["scl2_C_f"] - round(scl_cf(2), 2)) < 1e-9
# ---- gate H against the logistic gate with the SAME rule D_s (T = 4): matched activation rate ("Ha") and validation threshold ("Hr")
qa_ = [G4(s, "Ha")["Ds"]["vs_L0_same_rule_T4"] for s in SNRS]; qh_ = [G4(s, "Hr")["Ds"]["vs_L0_same_rule_T4"] for s in SNRS]
assert min(q_["p"] for q_ in qa_) > 0.05 and min(q_["p"] for q_ in qh_) > 0.05 and all(q_["fe_a"] == T1[s]["ds"] for q_, s in zip(qa_, SNRS))
put("gate.ha.ds.maxdiff", max(abs(q_["fe_a"] - q_["fe_b"]) for q_ in qa_), F_A4 + " P4_gates.Ha.Ds.vs_L0_same_rule_T4, max |Δ errors| over the four SNRs")
put("gate.ha.ds.minp", pval(min(q_["p"] for q_ in qa_)), F_A4 + " same pairs, smallest exact McNemar p")
put("gate.hr.ds.maxdiff", max(abs(q_["fe_a"] - q_["fe_b"]) for q_ in qh_), F_A4 + " P4_gates.Hr.Ds.vs_L0_same_rule_T4, max |Δ errors| over the four SNRs")
put("gate.hr.ds.minp", pval(min(q_["p"] for q_ in qh_)), F_A4 + " same pairs, smallest exact McNemar p")
for s in (2.5, 3.0):                                                             # D_s with gate H against SCL-2: the v7.7 keys h.d3.* are those of D_s (alpha_s = 0.3)
    assert G4(s, "Hr")["Ds"]["vs_scl2_T4"] == G4(s, "Hr")["D0.3"]["vs_scl2_T4"]
assert G4(2.0, "Hr")["Ds"]["vs_scl2_T4"] == G4(2.0, "Hr")["Da"]["vs_scl2_T4"] and G4(2.0, "Hr")["Ds"]["vs_scl2_T8"] == G4(2.0, "Hr")["Da"]["vs_scl2_T8"]
# ---- node weight at which the order of SCL-2 and a gated DSCF decoder reverses at 2.0 dB (all non-node weights equal to one)
NS_ = 1024 / S; cfl_ = lambda a_, G_, P_: (1 + 4 * a_) * (1 + NS_) + (G_ + a_ * P_) / S
wrev = lambda a_, G_: (cfl_(a_, G_, PD) - (1 + 4 * a_) - (scl_cf(2) - 2.0)) / (2.0 - (1 + 4 * a_))
a_l, a_h = T1[2.0]["a"], T1[2.0]["ah"]; wl, wh = wrev(a_l, G), wrev(a_h, GH)
assert abs(cfl_(a_l, G, PD) - cf(2.0, "Ds")) < 1e-9 and abs(cfl_(a_h, GH, PD) - G4(2.0, "Hr")["Ds"]["C_f"]) < 1e-9
assert 1 + 4 * a_l < 2 < 1 + 4 * a_h and cfl_(a_l, G, PD) > scl_cf(2) > cfl_(a_h, GH, PD) and wl > 2 and wh > 2
put("sens.node.l12", f"{wl:.1f}", "node weight above which D_s with the logistic gate (T = 4, 2.0 dB) costs less than SCL-2: Eq. (4) and the SCL count with weight w on node operations")
put("sens.node.h", f"{wh:.1f}", "node weight above which SCL-2 costs less than D_s with gate H (T = 4, 2.0 dB): same arithmetic")
# ---- share of the terms that belong to the gate and to the acceptance without CRC (ranker R, logistic gate, T = 4)
for s in SNRS:
    p_ = meta["points"][f"{s:g}"]; r_ = row(s, "nn2", 4); acc = p_["err_miss"] + p_["err_ml0"] + int(r_["err_pm"]) + int(r_["err_harm"])
    put(f"acc.share.{sk(s)}", pct(acc / int(r_["fe_end"]), 1), F_MAIN + " (err_miss + err_ml0 + err_pm + err_harm) / fe_end, R, T = 4")
    put(f"rank.share.{sk(s)}", pct(int(r_["err_rank"]) / int(r_["fe_end"]), 1), F_MAIN + " err_rank / fe_end, R, T = 4")

# ================================================================== v7.9: new numbers
# ---- EXP-027: every comparison of (1024,512) repeated on an independent test stream (95001) with the whole configuration locked
P27 = E27["points"]; K27 = {1.5: "1.5", 2.0: "2", 2.5: "2.5", 3.0: "3"}
assert E27["protocol_sha256"] == (RES / "confirm_stream" / f"PROTOCOL_EXP027_{TAG9}.sha256").read_text(encoding="utf-8").split()[0] and E27["stream"] if "stream" in E27 else True
assert E27["outcome"]["verdict"] == "K1" and E27["outcome"]["significantly_lower_at_equal_Cf"] == [] and E27["outcome"]["P1_undefined_at"] == [] and E27["deviations"] in ([], {}, None, "")
for s in SNRS:
    q_ = P27[K27[s]]; assert q_["frames"] == T1[s]["frames"] and q_["alpha_s"] == AS[s] and abs(q_["tau"] - P4(2.0)["tau_r"]) < 1e-12
    cl_ = q_["classes_T4"]["R"]; assert sum(cl_.values()) == q_["fe_T4"]["R"] and cl_["miss"] + cl_["multi"] + cl_["ml0"] == q_["floor"]
    assert min(q_["fe_T4"].values()) >= 100 and q_["floor"] >= 100
e27T = {s: P27[K27[s]]["P2_equal_T_R_vs_Ds"] for s in SNRS}; e27C = {s: P27[K27[s]]["P1_equal_expected_Cf_R_vs_Ds"] for s in SNRS}
hT = E27["holm_P2_equal_T"]; hC = E27["holm_P1_equal_expected_Cf"]; hG = E27["holm_P5_gate_H_vs_logistic"]; h3 = E27["holm_P3_Ds_vs_D03"]
assert e27T[1.5]["rel_diff"] < 0 and hT["1.5"]["p_holm"] < 0.05 and hT["2"]["p_holm"] > 0.05                      # equal T: lower at 1.5 dB, no significant difference at 2.0 dB,
assert e27T[2.5]["rel_diff"] > 0 and hT["2.5"]["p_holm"] < 0.05 and e27T[3.0]["rel_diff"] > 0 and hT["3"]["p_holm"] < 0.05   # higher at 2.5 and at 3.0 dB
assert all(e27C[s]["rel_diff"] > 0 for s in SNRS) and max(v_["p_holm"] for v_ in hC.values()) < 0.05              # equal expected C_f: higher at all four SNRs
assert max(v_["p_holm"] for v_ in h3.values()) < 0.05 and all(P27[k_]["P3_Ds_vs_D03"]["rel_diff"] < 0 for k_ in ("1.5", "2"))
assert min(v_["p_holm"] for v_ in hG.values()) > 0.05                                                              # gate H against the logistic gate: nothing significant after Holm
put("c27.frames.total", th(sum(P27[K27[s]]["frames"] for s in SNRS)), F_E27 + " sum of frames over the four SNRs")
put("c27.eqt.1p5", pct(abs(e27T[1.5]["rel_diff"]), 1), F_E27 + " points[1.5].P2_equal_T_R_vs_Ds |rel_diff|"); put("c27.eqt.1p5.p", pval(hT["1.5"]["p_holm"]), F_E27 + " holm_P2_equal_T[1.5].p_holm")
put("c27.eqt.2", pct(abs(e27T[2.0]["rel_diff"]), 1), F_E27 + " points[2].P2_equal_T_R_vs_Ds |rel_diff|"); put("c27.eqt.2.p", pval(hT["2"]["p_holm"]), F_E27 + " holm_P2_equal_T[2].p_holm")
put("c27.eqt.2p5", pct(e27T[2.5]["rel_diff"], 1), F_E27 + " points[2.5].P2_equal_T_R_vs_Ds rel_diff"); put("c27.eqt.3", pct(e27T[3.0]["rel_diff"], 1), F_E27 + " points[3].P2_equal_T_R_vs_Ds rel_diff")
put("c27.eqt.hi.maxp", pbound(max(hT["2.5"]["p_holm"], hT["3"]["p_holm"])), F_E27 + " larger Holm-adjusted p of P2 at 2.5 and 3.0 dB")
put("c27.eqcf.lo", pct(min(e27C[s]["rel_diff"] for s in SNRS), 1), F_E27 + " P1_equal_expected_Cf_R_vs_Ds rel_diff, min over the four SNRs")
put("c27.eqcf.hi", pct(max(e27C[s]["rel_diff"] for s in SNRS), 1), F_E27 + " same, max")
put("c27.eqcf.maxp", pbound(max(v_["p_holm"] for v_ in hC.values())), F_E27 + " holm_P1_equal_expected_Cf, largest Holm-adjusted p")
fs27 = [P27[K27[s]]["floor_share_R"] for s in SNRS]
put("c27.floor.lo", pct(min(fs27), 1), F_E27 + " floor_share_R, min over the four SNRs"); put("c27.floor.hi", pct(max(fs27), 1), F_E27 + " same, max")
g27 = {s: P27[K27[s]]["P5_gate_H_vs_logistic_Ds"] for s in SNRS}
put("c27.gateh.maxdiff", max(abs(g27[s]["fe_a"] - g27[s]["fe_b"]) for s in SNRS), F_E27 + " P5_gate_H_vs_logistic_Ds, max |Δ errors| over the four SNRs (T = 4)")
put("c27.gateh.minp", pval(min(g27[s]["p"] for s in SNRS)), F_E27 + " same pairs, smallest exact McNemar p (not adjusted)")
put("c27.gateh.minholm", pval(min(v_["p_holm"] for v_ in hG.values())), F_E27 + " holm_P5_gate_H_vs_logistic, smallest Holm-adjusted p")
# ---- EXP-023, confirmation stream 93001: the non-inferiority test as specified in its protocol (risk ratio on the same frames, margin 1.10,
#      95 % interval on the logarithmic scale with the paired variance (b + c) / ((a + b)(a + c)), one-sided level 2.5 %, Holm over four tests)
for q_ in (q25, q30, t25["vs_scl2"], t30["vs_scl2"]):
    a_, b_, c_ = q_["both"], q_["a_only"], q_["b_only"]; rr_ = (a_ + b_) / (a_ + c_); se_ = math.sqrt((b_ + c_) / ((a_ + b_) * (a_ + c_)))
    assert q_["fe_a"] == a_ + b_ and q_["fe_b"] == a_ + c_ and abs(rr_ - q_["rr"]) < 1e-12 and abs(se_ - q_["se_log"]) < 1e-12 and q_["margin"] == 1.1
    assert abs(math.log(q_["ci95"][0]) - (math.log(rr_) - 1.959963984540054 * se_)) < 1e-6 and abs(math.log(q_["ci95"][1]) - (math.log(rr_) + 1.959963984540054 * se_)) < 1e-6
assert q25["ci95"][1] < 1.1 < q30["ci95"][1] and H2["2.5|H_min"]["p_holm"] < 0.025 < H2["3|H_min"]["p_holm"]
for k_, q_ in (("2p5", q25), ("3", q30)):
    put(f"conf.rr.{k_}", f"{q_['rr']:.2f}", F_E23 + " Q2|H_min|T4|SCL2 rr (FER of the gated decoder / FER of SCL-2, same frames)")
    put(f"conf.rr.{k_}.ci", f"{q_['ci95'][0]:.2f}\\text{{--}}{q_['ci95'][1]:.2f}", F_E23 + " same pair, ci95 (logarithmic scale, paired variance)")
put("conf.ni.3.p", pval(H2["3|H_min"]["p_holm"]), F_E23 + " holm_Q2_noninferiority[3|H_min].p_holm (one-sided, H0: RR >= 1.10)")
put("conf.ni.level", "2.5", "gate_control/PROTOCOL_EXP023_20261129.md: one-sided level of the non-inferiority tests, in per cent")
f25_, f30_ = Fraction(T1[2.5]["scl2"], T1[2.5]["frames"]), Fraction(T1[3.0]["scl2"], T1[3.0]["frames"]); slope_ = math.log10(float(f25_ / f30_)) / 0.5
put("conf.margin.db", f"{math.log10(1.1) / slope_:.3f}", "log10(1.10) divided by the slope of log10 FER of SCL-2 between 2.5 and 3.0 dB (Table I), in dB")
put("conf.fer.fall", f"{float(f25_ / f30_):.0f}", "FER of SCL-2 at 2.5 dB divided by its FER at 3.0 dB (Table I)")
# ---- training hyper-parameters (the records of the retrained runs; the models of the paper use the same values:
#      scripts/train_failure_detector.py, scripts/train_corrector_v2.py, src/neural/failure_detector.py, code/polarlib/mlp.py)
gh_, rh_ = REPG[1]["gate_hyper"], REPG[1]["ranker_hyper"]
assert all(REPG[r_]["gate_hyper"] == gh_ and REPG[r_]["ranker_hyper"] == rh_ for r_ in (1, 2, 3)) and gh_["optimizer"] == rh_["optimizer"] == "Adam"
F_HP = "review_checks/models/rep1/gate.json"
put("hp.gate.epochs", gh_["epochs"], F_HP + " gate_hyper.epochs"); put("hp.gate.lr", f"{gh_['lr']:g}", F_HP + " gate_hyper.lr"); put("hp.gate.batch", gh_["batch"], F_HP + " gate_hyper.batch")
assert rh_["lr"] == 1e-3
put("hp.r.epochs", rh_["epochs"], F_HP + " ranker_hyper.epochs"); put("hp.r.lr", "10^{-3}", F_HP + " ranker_hyper.lr"); put("hp.r.batch", rh_["batch"], F_HP + " ranker_hyper.batch")
# ---- sizes of the training and validation sets as totals (the split by SNR is in the repository)
put("train.frames.total", th(sum(int(r_["frames_simulated"]) for r_ in tr)), "sc_error_dataset/collection_summary.csv (train): sum of frames_simulated")
put("val.frames.total", th(sum(int(r_["frames_simulated"]) for r_ in va)), "sc_error_dataset/collection_summary.csv (val): sum of frames_simulated")
put("val.fe.total", th(sum(int(r_["frame_errors_stream"]) for r_ in va)), "sc_error_dataset/collection_summary.csv (val): sum of frame_errors_stream")
assert sum(int(r_["frames_simulated"]) for r_ in tr) == 60900 and sum(int(r_["frames_simulated"]) for r_ in va) == 13050
# ---- orderings of Sec. IV against the late-start count of SCL-2 (243 weightings, activation rates of Table I at 2.0 dB)
o2 = LATE["orderings"]["2"]; assert LATE["combos"] == 243 and abs(LATE["activation"]["2"]["L12"] - T1[2.0]["a"]) < 1e-12 and abs(LATE["activation"]["2"]["H"] - T1[2.0]["ah"]) < 1e-12
assert o2["scl2"]["scl2_below_L12_D"] == o2["scl2"]["H_D_below_scl2"] == 243 and o2["scl2_late"]["scl2_below_L12_D"] == 243 and abs(LATE["unit"]["scl2_late"] - SCL2L) < 1e-12
assert abs(LATE["unit"]["2"]["H_D"] - G4(2.0, "Hr")["Ds"]["C_f"]) < 1e-9 and LATE["unit"]["2"]["H_D"] < SCL2L < LATE["unit"]["2"]["L12_D"]
put("sens.late.hd", o2["scl2_late"]["H_D_below_scl2"], F_LATE + " orderings[2].scl2_late.H_D_below_scl2 (of 243 weightings)")
for s in (2.5, 3.0):
    q, _ = vs(s, "Hr", "D0.3", 4)
    put(f"h.d3.{sk(s)}.t4.saving.late", f"{100 * (1 - q['C_f_gated'] / SCL2L):.0f}", F_A4 + f" points[{s:g}].P4_gates.Hr.D0.3.vs_scl2_T4 C_f_gated; 1 − C_f / C_f(SCL-2, late start)")
put("conf.ts.2p5.saving.late", f"{100 * (1 - t25['C_f'] / SCL2L):.0f}", F_E23 + " 1 - C_f / C_f(SCL-2, late start), per-SNR threshold, 2.5 dB")
put("conf.ts.3.saving.late", f"{100 * (1 - t30['C_f'] / SCL2L):.0f}", F_E23 + " same, 3.0 dB")

# ================================================================== v7.10: new numbers (the supervisor's annotations on v7.9, 12/12/2026)
TAG10 = "20261212"
EQ = js(RES / "eqcf_codes" / f"analysis_{TAG10}.json"); F_EQ = f"eqcf_codes/analysis_{TAG10}.json"
assert EQ["protocol_sha256"] == (RES / "eqcf_codes" / f"PROTOCOL_EXP028_{TAG10}.sha256").read_text(encoding="utf-8").split()[0]
# ---- the locked stream (EXP-027) is the main result of the abstract, Introduction and Conclusion (annotation 4)
for s in SNRS:
    put(f"c27.floorshare.{sk(s)}", pct(P27[K27[s]]["floor_share_R"], 1), F_E27 + f" points[{K27[s]}].floor_share_R (T = 4)")
q2_ = P27["2"]; cl2_ = q2_["classes_T4"]["R"]
put("c27.headroom.ds.2", pct(1 - q2_["floor"] / q2_["fe_T4"]["Ds"], 1), F_E27 + " 1 - floor / fe_T4[Ds] at 2.0 dB: the most that a genie ranker could remove")
put("c27.acc.share.2", pct((cl2_["miss"] + cl2_["ml0"] + cl2_["pm"] + cl2_["harm"]) / q2_["fe_T4"]["R"], 1), F_E27 + " (miss + ml0 + pm + harm) / fe_T4[R] at 2.0 dB")
assert V["c27.floor.lo"][0] == V["c27.floorshare.2"][0]           # the abstract quotes 2.0 dB, the lowest share of the four SNRs
# ---- size of the validation stream at 3.0 dB, where there are no training data (annotation 13)
assert PREP["val3"]["seed"] == [41002, 1024, 3] and "41002" in REPA[0]["by_snr"]["3"]["source"]
put("val3.frames", th(PREP["val3"]["frames"]), "gate_control/prepare_N1024_K512_20261129.json val3.frames (validation stream [41002, 1024, 3])")
# ---- worst case of one activated frame, one SC pass and T = 4 re-decodes in sequence (annotation 26): Eq. (4) with a = 1
put("wc.l.r", f"{cfl(1.0, G, PRk):.2f}", "Eq. (4) with a = 1: logistic gate and R, T = 4")
put("wc.h.d", f"{cfl(1.0, GH, PD):.2f}", "Eq. (4) with a = 1: gate H and a DSCF rule, T = 4")
# ---- per-SNR threshold of gate H against SCL-2 in the four codes (EXP-023, protocol addendum 2: the two highest SNRs of each code)
TS = []
for c_, (N_, K_) in (("B", (1024, 512)), ("C", (512, 256)), ("D", (1024, 768)), ("E", (1024, 256))):
    e_ = E23 if c_ == "B" else js(RES / "gate_control" / f"analysis_{c_}_20261129.json"); h_ = e_["holm_Q4_snr_threshold"]
    assert (e_["N"], e_["K"]) == (N_, K_) and e_["ni_margin"] == 1.1 and len(h_) == 4
    late_ = EQ["scl2_late"][f"{N_},{K_}"]; assert abs(late_["scl2"] - e_["scl2_C_f"]) < 0.006
    for k_ in sorted({k.split("|")[0] for k in h_}, key=float):
        t_ = e_["points"][k_]["snr_threshold"]["H_min"]; v_ = t_["vs_scl2"]
        TS.append(dict(code=(N_, K_), snr=float(k_), ni=h_[f"{k_}|noninferior"]["p_holm"], sup=h_[f"{k_}|superior"]["p_holm"], lower=v_["fe_a"] < v_["fe_b"],
                       save=1 - t_["C_f"] / e_["scl2_C_f"], save_late=1 - t_["C_f"] / late_["scl2_late"]))
assert len(TS) == 8 and all(t["ni"] < 0.025 for t in TS)                         # non-inferior at all eight points (one-sided 2.5 %, Holm)
put("ts4.sup", sum(t["sup"] < 0.05 and t["lower"] for t in TS), "gate_control/analysis_{B,C,D,E}_20261129.json holm_Q4_snr_threshold: points with a significantly lower FER than SCL-2 after Holm")
put("ts4.save.lo", f"{100 * min(t['save'] for t in TS):.0f}", "same files: 1 - C_f / C_f(SCL-2), smallest over the eight points")
put("ts4.save.hi", f"{100 * max(t['save'] for t in TS):.0f}", "same, largest")
put("ts4.save.late.lo", f"{100 * min(t['save_late'] for t in TS):.0f}", "same against the late-start count of SCL-2 (" + F_EQ + " scl2_late)")
put("ts4.save.late.hi", f"{100 * max(t['save_late'] for t in TS):.0f}", "same, largest")
# ---- the three further codes at equal expected C_f (Fig. 3(b), annotation 33); floor share of the four codes with the locked stream for (1024,512)
for (N, K) in EXTRA:
    put(f"x{N}k{K}.eqcf", pct(EQ["codes"][f"{N},{K}"]["eqB"]["rel"], 1, True), F_EQ + f" codes[{N},{K}].eqB.rel (R with T = 4 against D_s mixed over T' and T'+1)")
fsl = [float(V["c27.floorshare.2"][0])] + [float(V[f"x{N}k{K}.de.floorshare.nn"][0]) for (N, K) in EXTRA]
put("codes.floorl.min", f"{min(fsl):.0f}", "smallest floor share of the ranker's errors at the design SNR, four codes ((1024,512): locked stream)")
put("codes.floorl.max", f"{max(fsl):.0f}", "largest such share, four codes")
# ---- Clopper-Pearson half-width over the entries of Table I (Fig. 2(a) of v7.9 is gone)
relt = 0.0
for s in SNRS:
    v = T1[s]; n = v["frames"]
    for k_, n_ in [(v[x], n) for x in ("sc", "d3", "ds", "nn", "hs", "scl2")] + ([v["scl4"]] if v["scl4"] else []):
        lo, hi = cp(k_, n_); relt = max(relt, hi / (k_ / n_) - 1, 1 - lo / (k_ / n_))
put("tab1.ci.maxrel", f"{math.ceil(100 * relt):d}", "largest relative half-width of the Clopper-Pearson 95 % interval over the entries of Table I, rounded up")
# ---- annotation 40: the ranker against D_s (per-SNR validation alpha) half a dB below the design SNR, four codes. EXP-029 (protocol
#      results/half_db_ds/PROTOCOL_EXP029_20261212.md) adds D_s for (512,256) at 1.5 dB; for (1024,256) at 1.0 dB and (1024,768) at 2.5 dB
#      the pooled alpha of the EXP-021 run is already the validation optimum of that SNR, and (1024,512) uses its main run.
AVL = {(1024, 512): js(RS / f"alpha_validation_by_snr_N1024_K512_{TAG}.json"), (512, 256): av5, (1024, 256): av2, (1024, 768): av}
LO = []
for (N, K) in ((1024, 512),) + EXTRA:
    if (N, K) == (1024, 512):                                         # alpha = 0.7 at 1.5 dB: the a07 run on the frames of the main run
        s_ = 1.5; rows_ = rd(RS / f"N1024_K512_{TAG}_a07.csv"); pp_ = rd(RS / f"N1024_K512_{TAG}_a07_pairs.csv")
        assert all(row(s_, "nn2", T, rows_)["fe_end"] == row(s_, "nn2", T, main)["fe_end"] for T in range(1, 9))
    elif (N, K) == (512, 256):
        s_ = XC[(N, K)][2]["design_ebn0_db"] - 0.5; rows_ = rd(RS / f"N512_K256_{TAG10}_a07.csv"); pp_ = rd(RS / f"N512_K256_{TAG10}_a07_pairs.csv")
        for m_ in ("nn2", "dscf"):                                   # same frames, gate and ranker as the EXP-021 run
            assert all(row(s_, m_, T, rows_)["fe_end"] == row(s_, m_, T, XC[(N, K)][0])["fe_end"] for T in range(1, 9)), m_
    else:
        s_ = XC[(N, K)][2]["design_ebn0_db"] - 0.5; rows_, pp_ = XC[(N, K)][0], XC[(N, K)][1]
    rt_, rn_ = row(s_, "dscf_a", 4, rows_), row(s_, "nn2", 4, rows_)
    assert abs(float(rt_["alpha"]) - AVL[(N, K)]["by_snr"][f"{s_:g}"]["best_alpha"]) < 1e-9, (N, K)
    q4_, q5_ = pr(s_, "dscf_a|nn2", 4, 4, pp_), pr(s_, "dscf_a|nn2", 5, 4, pp_)
    assert int(q4_["fe_a"]) == int(rt_["fe_end"]) and int(q4_["fe_b"]) == int(rn_["fe_end"])
    LO.append(dict(d=rel(int(rn_["fe_end"]), int(rt_["fe_end"])), p=float(q4_["mcnemar_exact_p"]),
                   cancels=int(q5_["fe_a"]) <= int(q5_["fe_b"]) or float(q5_["mcnemar_exact_p"]) > 0.05))
assert len(LO) == 4 and all(x["d"] < 0 and x["cancels"] for x in LO)
put("codes.lods.min", f"{100 * min(-x['d'] for x in LO):.1f}", "regime_study runs half a dB below the design SNR: smallest relative FER reduction of R against D_s at T = 4, four codes")
put("codes.lods.max", f"{100 * max(-x['d'] for x in LO):.1f}", "same, largest")
assert sum(x["p"] < 0.05 for x in LO) == 4                          # the text says "significantly in all four codes"
put("codes.lods.sig", sum(x["p"] < 0.05 for x in LO), "same: codes with exact McNemar p < 0.05")
# ---- EXP-030 (POST HOC, 12/12/2026): SCL-2 behind the same gate and gate H with the pooled tau against the logistic gate, from the stored
#      per-frame outcomes of EXP-023 only (scripts/posthoc_gated_scl.py, results/posthoc_gated_scl/analysis_20261212.json)
PH = js(RES / "posthoc_gated_scl" / f"analysis_{TAG10}.json"); F_PH = f"posthoc_gated_scl/analysis_{TAG10}.json"
PP = PH["points"]; assert len(PP) == 8 and PH["classification"].startswith("POST HOC")
for k_, v_ in PP.items():                                           # the flip decoder is the one of ts4 (same frames, same counts)
    c_ = {(1024, 512): "B", (512, 256): "C", (1024, 768): "D", (1024, 256): "E"}[(v_["N"], v_["K"])]
    e_ = E23 if c_ == "B" else js(RES / "gate_control" / f"analysis_{c_}_20261129.json"); t_ = e_["points"][f"{v_['snr']:g}"]["snr_threshold"]["H_min"]
    assert v_["flip"]["fe"] == t_["fe"] and abs(v_["flip"]["C_f"] - t_["C_f"]) < 1e-12 and v_["gated_scl2"]["C_f"] < v_["flip"]["C_f"]
assert all(v["flip"]["fe"] < v["gated_scl2"]["fe"] for v in PP.values())
put("gscl.excess.max", pct(max(v["gated_scl2"]["fe"] / v["scl2"]["fe"] - 1 for v in PP.values()), 1), F_PH + " largest relative excess of the errors of gated SCL-2 over SCL-2")
assert min(v["gated_scl2"]["fe"] / v["scl2"]["fe"] for v in PP.values()) >= 1
# v7.11 (annotation 19): the count in the 12/12 file omits the PM update of the first SC pass; its range (12-24 %, printed by v7.10) is kept
# here as an assertion only, and gscl.cnt.lo / gscl.cnt.hi are defined below from the file of 18/12, which follows Eq. (4)
assert (f"{100 * min(1 - v['gated_scl2']['C_f'] / v['flip']['C_f'] for v in PP.values()):.0f}", f"{100 * max(1 - v['gated_scl2']['C_f'] / v['flip']['C_f'] for v in PP.values()):.0f}") == ("12", "24")
put("gscl.fewer.lo", pct(min(1 - v["flip"]["fe"] / v["gated_scl2"]["fe"] for v in PP.values()), 1), F_PH + " 1 - fe(flip) / fe(gated SCL-2), smallest")
put("gscl.fewer.hi", pct(max(1 - v["flip"]["fe"] / v["gated_scl2"]["fe"] for v in PP.values()), 1), F_PH + " same, largest")
put("gscl.sig", sum(p_ < 0.05 for p_ in PH["holm_flip_vs_gated_scl2"].values()), F_PH + " holm_flip_vs_gated_scl2 < 0.05 (eight points)")
put("hpool.sig", sum(p_ < 0.05 and PP[k_]["pooledH_vs_G12"]["fe_a"] > PP[k_]["pooledH_vs_G12"]["fe_b"] for k_, p_ in PH["holm_pooledH_vs_G12"].items()),
    F_PH + " holm_pooledH_vs_G12 < 0.05 with more errors for the pooled gate H (eight points)")
# ---- the pooled tau of gate H against SCL-2 in the three further codes: where non-inferiority was not shown (pre-specified Q2 family)
NIF = []
for c_ in "CDE":
    e_ = js(RES / "gate_control" / f"analysis_{c_}_20261129.json")
    for k_, v_ in e_["holm_Q2_noninferiority"].items():
        if k_.endswith("|H_min") and v_["p_holm"] >= 0.025:
            NIF.append((e_["N"], e_["K"], k_.split("|")[0], e_["points"][k_.split("|")[0]]["pairs"]["Q2|H_min|T4|SCL2"], v_["p_holm"]))
assert [(n_, k_, s_) for n_, k_, s_, _, _ in NIF] == [(512, 256, "3")]
q_ = NIF[0][3]
put("hpool.c.rr", f"{q_['rr']:.2f}", "gate_control/analysis_C_20261129.json points[3].pairs[Q2|H_min|T4|SCL2].rr")
put("hpool.c.ci", f"{q_['ci95'][0]:.2f}\\text{{--}}{q_['ci95'][1]:.2f}", "same pair, ci95")
put("hpool.c.p", pval(NIF[0][4]), "gate_control/analysis_C_20261129.json holm_Q2_noninferiority[3|H_min].p_holm")

# ================================================================== v7.11: new numbers (the supervisor's 33 annotations on v7.10-update, 18/12/2026)
TAG11 = "20261218"
# ---- annotations 19 and 26: SCL-2 behind the same gate, counted as Eq. (4) counts the flip decoder (PM update of the first pass on every frame)
PH2 = js(RES / "posthoc_gated_scl" / f"analysis_{TAG11}.json"); F_PH2 = f"posthoc_gated_scl/analysis_{TAG11}.json"
PP2 = PH2["points"]; assert list(PP2) == list(PP) and PH2["classification"].startswith("POST HOC")
for k_, v_ in PP2.items():                                           # same frames, same error counts, same flip count; only the count of gated SCL-2 differs, by N/S
    o_ = PP[k_]; S_ = v_["N"] * int(math.log2(v_["N"])); assert S_ == v_["S"]
    assert v_["flip"]["fe"] == o_["flip"]["fe"] and v_["gated_scl2"]["fe"] == o_["gated_scl2"]["fe"] and v_["scl2"]["fe"] == o_["scl2"]["fe"] and v_["frames"] == o_["frames"]
    assert abs(v_["flip"]["C_f"] - o_["flip"]["C_f"]) < 1e-12 and abs(v_["gated_scl2"]["C_f"] - o_["gated_scl2"]["C_f"] - v_["N"] / S_) < 1e-12
    assert abs(v_["gated_scl2"]["C_f"] - (1 + v_["N"] / S_ + v_["gate_ops"] / S_ + v_["activation"] * v_["scl2"]["C_f"])) < 1e-12 and v_["gate_ops"] == v_["K"]
    assert v_["gated_scl2"]["C_f"] < v_["flip"]["C_f"]               # "SCL-2 behind the same gate has a lower count" (Conclusion) at all eight points
sv_ = [1 - v["gated_scl2"]["C_f"] / v["flip"]["C_f"] for v in PP2.values()]
put("gscl.cnt.lo", f"{100 * min(sv_):.0f}", F_PH2 + " 1 - C_f(gated SCL-2) / C_f(gated flip decoder), smallest; gated SCL-2 = (1 + N/S) + K/S + a C_f(SCL-2), the convention of Eq. (4)")
put("gscl.cnt.hi", f"{100 * max(sv_):.0f}", F_PH2 + " same, largest")
assert all(abs(PH2["holm_flip_vs_gated_scl2"][k_] - PH["holm_flip_vs_gated_scl2"][k_]) <= 1e-9 * PH["holm_flip_vs_gated_scl2"][k_] for k_ in PP2)
# ---- annotations 22 and 25: the ideal ranker in the FER figure, on the DEVELOPMENT stream of that figure (logistic gate), not the locked stream of Fig. 4
for s in (1.5, 2.0):
    assert T1[s]["floor"] == int(vrow(s, "L0", "R", 4)["floor"]) and T1[s]["floor"] != P27[K27[s]]["floor"] and T1[s]["frames"] == int(vrow(s, "L0", "R", 4)["frames"])
    put(f"dev.floor.{sk(s)}", th(T1[s]["floor"]), F_META + f" points[{s:g}]: err_miss + err_multi + err_ml0 on the development stream (logistic gate); = review_checks/variants_{TAG4}.csv floor")
    assert T1[s]["floor"] / T1[s]["frames"] < P4(s)["scl2"]["fer"]   # the ideal ranker lies below SCL-2 at both SNRs of the figure (not stated as a result: a genie)
# ---- annotation 18: frames simulated against frames stored (every SC failure + the subsampled correct frames)
st_ = {}
for nm_, rows_ in (("train", tr), ("val", va)):
    st_[nm_] = sum(int(r_["frame_errors_stream"]) + int(r_["correct_kept"]) for r_ in rows_)
    assert st_[nm_] == sum(v_["frames_kept"] for v_ in AUD["audit"][nm_]["by_snr"].values())
    for r_ in rows_:                                                 # "weighted by the inverse of their stored fraction", one weight per SNR
        assert int(r_["correct_total"]) == int(r_["frames_simulated"]) - int(r_["frame_errors_stream"])
        assert abs(float(r_["correct_weight"]) - int(r_["correct_total"]) / int(r_["correct_kept"])) < 1e-3
    put(f"{nm_}.stored.total", th(st_[nm_]), f"sc_error_dataset/collection_summary.csv ({nm_}): sum of frame_errors_stream + correct_kept")
assert (st_["train"], st_["val"]) == (12365, 5293)
# ---- annotation 24: design SNR of the three further codes (caption of Fig. 2(b))
for (N, K) in EXTRA:
    put(f"x{N}k{K}.design", f"{XC[(N, K)][2]['design_ebn0_db']:.1f}", f"regime_study/models/N{N}_K{K}/gate.json design_ebn0_db")
assert [V[f"x{N}k{K}.design"][0] for (N, K) in EXTRA] == ["2.0", "1.5", "3.0"]
# ---- annotation 15: Platt scaling is no longer mentioned. The check that justifies it: every Platt slope is positive (order preserved) and the
#      99 % rule applied to the raw logits activates exactly the same stored validation and test frames as the calibrated gate of the paper
PL = js(RC / f"gate_platt_invariance_N1024_K512_{TAG11}.json")
assert PL["all_slopes_positive"] and len(PL["platt_slopes"]) == 7 and PL["min_slope"] > 1 and all(PL["refit_equals_stored"].values())
assert [c_["split"] for c_ in PL["comparison"]] == ["val", "test"] and all(c_["frames_decided_differently"] == 0 for c_ in PL["comparison"])
assert PL["comparison"][0]["stored_frames"] == st_["val"] and PL["threshold_on_raw_logit"]["val_logits_strictly_between"] == 0

# ================================================================== figure data (everything that is drawn, checked by --check)
FD = {}                     # figure -> series -> values; written to figdata_v711.json
R6 = lambda x: float(f"{float(x):.10g}")

# ---- Fig. 2: Eq. (4) against the activation rate, T = 4
FD["extra_cost"] = dict(
    lines={k: dict(G=G_, P=P_, intercept=R6(cfl(0.0, G_, P_)), slope=R6(cfl(1.0, G_, P_) - cfl(0.0, G_, P_)), breakeven_scl2=R6(be[k]), breakeven_scl2_late=R6(bl[k]))
           for k, (G_, P_) in (("L12_R", (G, PRk)), ("L12_D", (G, PD)), ("H_R", (GH, PRH)), ("H_D", (GH, PD)))},
    scl2=R6(scl_cf(2)), scl2_late=R6(SCL2L), scl4=R6(scl_cf(4)), activation={f"{s:g}": R6(T1[s]["a"]) for s in SNRS}, activation_h={f"{s:g}": R6(T1[s]["ah"]) for s in SNRS})

# ---- Fig. 3: (a) FER against Eb/N0, T = 4; (b), (c) FER against C_m and C_f for T = 1..8 at 1.5 and 2.0 dB
f3 = dict(a={}, b={}, c={})
relhw = 0.0
for s in SNRS:
    v = T1[s]; n = v["frames"]; pt = {}
    for key, k_, n_ in (("SC", v["sc"], n), ("D0.3", v["d3"], n), ("Ds", v["ds"], n), ("R", v["nn"], n), ("SCL-2", v["scl2"], n), ("floor", v["floor"], n)) + \
            ((("SCL-4",) + v["scl4"],) if v["scl4"] else ()):
        lo, hi = cp(k_, n_); p_ = k_ / n_; pt[key] = dict(fe=k_, frames=n_, fer=R6(p_), lo=R6(lo), hi=R6(hi)); relhw = max(relhw, hi / p_ - 1, 1 - lo / p_)
    f3["a"][f"{s:g}"] = pt
    assert v["floor"] == meta["points"][f"{s:g}"]["err_miss"] + meta["points"][f"{s:g}"]["err_multi"] + meta["points"][f"{s:g}"]["err_ml0"]
put("fig.ci.maxrel", f"{math.ceil(100 * relhw):d}", "largest relative half-width of the Clopper-Pearson 95 % interval over the points of Fig. 3(a), rounded up")
sl_ = {L_: {i["item"]: i["ops"] for i in cuw["components"]["scl"][f"L{L_}"]} for L_ in (2, 4)}
SCLM = {L_: next(v for k, v in sl_[L_].items() if "node operations" in k) / S for L_ in (2, 4)}        # C_m of SCL-L: its node operations only
assert SCLM == {2: 2.0, 4: 4.0}
for s in (1.5, 2.0):
    for ru in ("D0.3", "Ds", "R"):
        rows = [vrow(s, "L0", ru, T) for T in range(1, 9)]
        f3["b"][f"{s:g}|{ru}"] = dict(x=[R6(r["C_m"]) for r in rows], fer=[R6(r["fer"]) for r in rows])
        f3["c"][f"{s:g}|{ru}"] = dict(x=[R6(r["C_f"]) for r in rows], fer=[R6(r["fer"]) for r in rows])
    rows = [vrow(s, "Hr", "Ds", T) for T in range(1, 9)]
    f3["c"][f"{s:g}|Ds|H"] = dict(x=[R6(r["C_f"]) for r in rows], fer=[R6(r["fer"]) for r in rows])
    for Lz in (2, 4):
        fer = P4(s)["scl2"]["fer"] if Lz == 2 else (SCL4[s]["fer"] if s in SCL4 else None)
        if fer is not None:
            f3["b"][f"{s:g}|SCL-{Lz}"] = dict(x=[R6(SCLM[Lz])], fer=[R6(fer)]); f3["c"][f"{s:g}|SCL-{Lz}"] = dict(x=[R6(scl_cf(Lz))], fer=[R6(fer)])
    f3["c"][f"{s:g}|ideal"] = dict(fe=T1[s]["floor"], frames=T1[s]["frames"], fer=[R6(T1[s]["floor"] / T1[s]["frames"])])   # v7.11: ideal ranker, development stream
FD["fig2_fer"] = f3

# ---- Fig. 4: six-term budget at T = 4, in units of the rule-invariant floor. v7.10: on the locked stream of EXP-027 (annotation 4)
fb = {}
for s in SNRS:
    q_ = P27[K27[s]]; fl = q_["floor"]; g = {"floor": fl}
    for lab in ("D0.3", "Ds", "R"):
        cl = {k_: q_["classes_T4"][lab][k_] for k_ in ("miss", "multi", "ml0", "rank", "pm", "harm")}
        assert sum(cl.values()) == q_["fe_T4"][lab] and cl["miss"] + cl["multi"] + cl["ml0"] == fl
        g[lab] = dict(classes=cl, total=q_["fe_T4"][lab])
    fb[f"{s:g}"] = g
FD["fig4_budget"] = fb

# ---- Fig. 3: ranker against D_s of the same training run, T = 4. v7.10: interval of delta = exp(ln RR +- 1.96 se) - 1 with the
#      delta-method se of ln RR (annotation 29), and equal expected C_f for the three further codes (annotation 33), from EXP-028
CI = lambda e_: {f"{k}{x}": R6(100 * e_[k][y]) for k in ("eqT", "eqB") for x, y in (("", "rel"), ("_lo", "lo"), ("_hi", "hi"))}
fr = dict(runs={}, codes={})
for s in SNRS:
    for i, g in enumerate(RUNS):
        r = R1(s, g); e_ = EQ["runs"][f"{s:g}|{g}"]
        assert abs(e_["eqT"]["rel"] - r["eqT_R_vs_Ds"]["rel_diff"]) < 1e-12 and abs(e_["eqB"]["rel"] - r["eqB_C_f_R_vs_Ds"]["rel_diff"]) < 1e-12
        a_, b_ = r["eqT_R_vs_Ds"]["a_only_wrong"], r["eqT_R_vs_Ds"]["b_only_wrong"]; fa_, fb_ = r["eqT_R_vs_Ds"]["fe_a"], r["eqT_R_vs_Ds"]["fe_b"]
        assert abs(e_["eqT"]["se_log"] / math.sqrt((a_ + b_) / (fa_ * fb_)) - 1) < 1e-4                   # = the paired variance of the non-inferiority test
        fr["runs"][f"{s:g}|{i + 1}"] = dict(alpha=r["alpha_this_snr"], **CI(e_))
for (N, K), (pp_, de_) in (((512, 256), (XC[(512, 256)][1], g5["design_ebn0_db"])), ((1024, 256), (rbp, de2)), ((1024, 768), (rap, de))):
    e_ = EQ["codes"][f"{N},{K}"]; q = pr(de_, "dscf_a|nn2", 4, 4, pp_)
    assert abs(e_["snr"] - de_) < 1e-12 and abs(e_["eqT"]["rel"] - rel(int(q["fe_b"]), int(q["fe_a"]))) < 1e-12
    fr["codes"][f"{N},{K}"] = dict(snr=de_, alpha=e_["alpha"], T_low=e_["eqB"]["T_low"], theta=R6(e_["eqB"]["theta"]), p_eqB=R6(e_["eqB"]["p"]), **CI(e_))
assert abs(fr["codes"]["512,256"]["eqT"] - float(V["x512k256.de.delta.nn.dt"][0])) < 0.05 and abs(fr["codes"]["1024,256"]["eqT"] - float(V["x1024k256.a04.delta"][0])) < 0.05
assert abs(abs(fr["codes"]["1024,768"]["eqT"]) - float(V["x1024k768.a05.absdelta"][0])) < 0.05
FD["fig3_robust"] = fr
eb_ = [v["eqB_lo"] for k, v in fr["runs"].items()]
put("rob.eqb.minlow", f"{min(eb_):+.1f}", "smallest lower end of the 95 % interval (delta method on ln RR) of the relative FER difference at equal expected C_f, four runs and four SNRs (Fig. 3(a))")
assert min(eb_) > -1.0                                      # "not significantly lower at equal expected C_f in any run": every interval reaches above -1 %
assert all(v["eqB"] > 0 for v in fr["runs"].values())       # and every point estimate is on the "ranker worse" side
sig_ = sum(v["eqB_lo"] > 0 for v in fr["runs"].values())       # v7.10 audit: intervals that exclude 0, not just point estimates above it
assert len(fr["runs"]) == 16 and sig_ == 13, (len(fr["runs"]), sig_)
put("rob.eqb.sig", str(sig_), "runs and SNRs (Fig. 2(a)) whose 95 % interval of delta at equal expected C_f lies above 0")
put("rob.eqb.n", str(len(fr["runs"])), "four training runs times four SNRs (Fig. 2(a))")
for s in SNRS:                                              # "at equal T the ranker is significantly better at 1.5 dB only"
    for g in RUNS:
        q = R1(s, g)["eqT_R_vs_Ds"]
        assert (q["rel_diff"] < 0 and q["p"] < 0.05) if s == 1.5 else (q["rel_diff"] > 0 or q["p"] > 0.05), (s, g)
# "With the pooled alpha, which follows the lowest training SNR": (1024,256) and (1024,768)
for av_ in (av2, av):
    lo_ = min(av_["by_snr"], key=float); assert abs(av_["by_snr"][lo_]["best_alpha"] - av_["pooled_best_alpha"]) < 1e-9
assert all(v["scl4"] is None or v["scl4"][0] >= 100 for v in T1.values())                                   # Table I: SCL-4 entries too
assert d768 < 0 < d256                                      # signs typed in "Other codes": -|delta| for (1024,768), +delta for (1024,256)
for s in SNRS:                                              # "SCL-4 lies below the floor in Fig. 3(a)"
    pt = f3["a"][f"{s:g}"]; assert "SCL-4" not in pt or pt["SCL-4"]["hi"] < pt["floor"]["lo"], s
FD["fig2_fer"] = {"c": f3["c"]}                                      # v7.10: only the panel that is drawn (FER against C_f)
FILES.append(w("figdata_v711.json", [json.dumps(FD, indent=1, sort_keys=True)]))

# ---- numbers file and address table
L = ["%% GENERATED by tools/make_v711.py — do not edit. One definition per number used in the text.",
     r"\makeatletter",
     r"\newcommand{\V}[1]{\@ifundefined{v711@#1}{\errmessage{P01 v7.11: undefined number #1}}{\csname v711@#1\endcsname}}"]
for k in sorted(V):
    L.append(f"\\expandafter\\def\\csname v711@{k}\\endcsname{{{V[k][0]}}}")
L.append(r"\makeatother")
FILES.append(w("numbers_v711.tex", L))

def plain(s):
    return s.replace("\\text{--}", "–").replace("\\times10^{", "e").replace("}", "").replace("{", "").replace("\\", "")


# v7.11: every number that v7.10 printed keeps its value EXCEPT the two keys of the corrected count of gated SCL-2
CHANGED = ("gscl.cnt.hi", "gscl.cnt.lo")   # v7.11 (annotation 19): gated SCL-2 counted with the PM update of the first pass, as Eq. (4) does
old = OUT / "numbers_v710.tex"
if old.exists():
    o = dict(re.findall(r"\\csname v710@([^\\]+)\\endcsname\{(.*)\}$", old.read_text(encoding="utf-8"), flags=re.M))
    diff = sorted(k for k in o if k not in V or V[k][0] != o[k])
    assert diff == sorted(CHANGED), diff
    CH = ["| khoá ĐỔI GIÁ TRỊ ở v7.11 | v7.10 | v7.11 | nguồn |", "|---|---|---|---|"] + [f"| `{k}` | {plain(o[k])} | {plain(V[k][0])} | {V[k][1].replace('|', '/')} |" for k in diff]
    CH += ["", "| khoá mới ở v7.11 | giá trị in | nguồn |", "|---|---|---|"] + [f"| `{k}` | {plain(V[k][0])} | {V[k][1].replace('|', '/')} |" for k in sorted(V) if k not in o]
    FILES.append(w("changes_v711.md", CH))

MS = "P01_cost_accounted_selective_neural_SCF_v7_11.tex"
FIGS = ("fig3_fer_v711", "fig2_robust_v711", "fig4_budget_v711")          # FER, robustness, budget: Figs. 3, 2 and 4 of v7.10 (drawing order kept)
EXTRA_FIG = "extra_cost_v711"                                          # v7.9: Fig. 2 of v7.8 with the second SCL-2 line, NOT in the five-page paper
used = None
if CHECK is not None or (OUT / MS).exists():
    tex = (CHECK or OUT / MS).read_text(encoding="utf-8")
    body = "\n".join(l for l in tex.splitlines() if not l.lstrip().startswith("%"))
    used = re.findall(r"\\V\{([^}]*)\}", body)
A = ["| khoá | giá trị in | nguồn |", "|---|---|---|"]
for k in sorted(V):
    if used is None or k in used:
        A.append(f"| `{k}` | {plain(V[k][0])} | {V[k][1].replace('|', '/')} |")
FILES.append(w("addresses_v711.md", A))

bad = 0
if CHECK is not None:
    undef = sorted(set(used) - set(V))
    for k in undef:
        print("UNDEFINED in manuscript:", k); bad += 1
    for name, txt in FILES:
        p = OUT / name
        if not p.exists() or p.read_text(encoding="utf-8") != txt:
            print("DIFFERS from regenerated:", name); bad += 1
    for f in FIGS:
        if not (OUT.parent / "figures" / f"{f}.pdf").exists():
            print("MISSING figure:", f); bad += 1
        if body.count(f"{f}.pdf") != 1:
            print("figure not included exactly once:", f); bad += 1
    hard = re.findall(r"(?<![\w.{\\])\d+\.\d+\\times10\^\{-?\d+\}", body)
    print(f"check: {len(set(used))} distinct numbers used via \\V ({len(used)} uses), {len(V)} defined, {len(undef)} undefined, "
          f"{len(hard)} hand-typed scientific-notation literals in the text, {len(FIGS)} data figures, {bad} problem(s)")
    sys.exit(1 if bad else 0)

if used is not None:
    for k in sorted(set(used) - set(V)):
        print("UNDEFINED in manuscript:", k)
OUT.mkdir(parents=True, exist_ok=True)
for name, txt in FILES:
    (OUT / name).write_text(txt, encoding="utf-8")

# ================================================================== figures
# One identity per colour in every figure: blue = DSCF with alpha = 0.3, orange = DSCF with the tuned alpha, aqua = ranker R
# (three hues validated for all pairs under colour-vision deficiency); list decoding, SC and the floor in neutral inks.
# Marker shape and line style repeat the identity, so every figure also reads in greyscale print.
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
VIOLET, YELLOW, RED = "#6a4ce2", "#f2a600", "#ec4647"          # rank, PM, harm (validated as a set)
G1, G2, G3 = "#cfcfcf", "#a3a3a3", "#767676"                    # miss, multi, ML0: one neutral ramp for the rule-invariant terms
plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],     # TrueType only: an OpenType/CFF face is embedded wrongly as Type 42
                     "mathtext.fontset": "stix", "axes.linewidth": 0.6, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "hatch.linewidth": 0.5,
                     "legend.fontsize": 6.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
FIGDIR = OUT.parent / "figures"; FIGDIR.mkdir(exist_ok=True)
STY = {"D0.3": dict(color=BLUE, marker="s", mfc="white", ls="--"), "Ds": dict(color=ORANGE, marker="^", mfc="white", ls="-."), "R": dict(color=AQUA, marker="o", ls="-")}
LAB = {"D0.3": r"$\mathcal{D}_{0.3}$", "Ds": r"$\mathcal{D}_{\mathrm{s}}$", "R": r"$\mathcal{R}$ (ranker)"}          # v7.9: rules in calligraphic letters
GH_ = r"gate $\mathcal{H}$"


def save(fig, name):
    fig.savefig(FIGDIR / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": "tools/make_v711.py"})
    fig.savefig(FIGDIR / f"{name}.png", dpi=220); plt.close(fig)


def grid(ax, which="both"):
    ax.grid(True, which=which, lw=0.3, color=GRID); ax.set_axisbelow(True)


# ---- Fig. 2
d2f = FD["extra_cost"]; fig, ax = plt.subplots(figsize=(3.45, 1.50))
aa = np.geomspace(0.004, 0.75, 240)
for k, col, ls, mk in (("L12_R", AQUA, "-", "o"), ("L12_D", ORANGE, "-", "^"), ("H_R", AQUA, (0, (1, 1.2)), "o"), ("H_D", ORANGE, (0, (1, 1.2)), "^")):
    ln = d2f["lines"][k]; f_ = lambda x: ln["intercept"] + ln["slope"] * x
    ax.plot(aa, f_(aa), color=col, ls=ls, lw=1.1)
    xs = np.array([d2f["activation" if k.startswith("L12") else "activation_h"][f"{s:g}"] for s in SNRS])
    ax.plot(xs, f_(xs), ls="none", marker=mk, ms=3.2, mew=0.8, color=col, mfc=col if k.startswith("L12") else "white", zorder=3)
    ax.plot([ln["breakeven_scl2"]], [d2f["scl2"]], ls="none", marker="|", ms=7, mew=0.9, color=INK, zorder=4)
    ax.plot([ln["breakeven_scl2_late"]], [d2f["scl2_late"]], ls="none", marker="|", ms=7, mew=0.9, color=INK, zorder=4)
ax.axhline(d2f["scl2_late"], color=INK, lw=0.8, ls=(0, (4, 2)))          # v7.9: SCL-2 whose second path starts at the first information bit
for Lz in (2, 4):
    ax.axhline(d2f[f"scl{Lz}"], color=INK, lw=0.8); ax.text(0.0042, d2f[f"scl{Lz}"] + 0.07, f"SCL-{Lz}", fontsize=6.3, color=INK, va="bottom")
for s in SNRS:
    x = d2f["activation"][f"{s:g}"]; ax.axvline(x, color=GRID, lw=0.6, zorder=0); ax.text(x, 6.13, f"{s:.1f} dB", fontsize=6.0, color=INK2, ha="center", va="bottom")
be_ = {k: 100 * d2f["lines"][k]["breakeven_scl2"] for k in d2f["lines"]}
ax.annotate(f"{be_['L12_R']:.1f}–{be_['L12_D']:.1f} %", xy=(d2f["lines"]["L12_R"]["breakeven_scl2"], d2f["scl2"]), xytext=(0.034, 3.45), fontsize=6.2, color=INK,
            ha="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2, shrinkA=1, shrinkB=2))
ax.annotate(f"{be_['H_R']:.1f}–{be_['H_D']:.1f} %", xy=(d2f["lines"]["H_D"]["breakeven_scl2"], d2f["scl2"]), xytext=(0.52, 1.55), fontsize=6.2, color=INK,
            ha="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2, shrinkA=1, shrinkB=2))
ax.text(0.0042, d2f["lines"]["L12_D"]["intercept"] - 0.10, "logistic gate", fontsize=6.3, color=INK, va="top")
ax.text(0.0135, d2f["lines"]["H_D"]["intercept"] + 0.10, GH_, fontsize=6.3, color=INK, va="bottom")
ax.set_xscale("log"); ax.set_xlim(0.0038, 0.78); ax.set_ylim(0.75, 6.1); grid(ax, "major")
ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]); ax.set_xticklabels(["0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5"]); ax.minorticks_off()
ax.set_xlabel(r"Activation rate $a$"); ax.set_ylabel(r"$C_{\mathrm{f}}$ (SPE)")
ax.legend(handles=[Line2D([], [], color=AQUA, lw=1.1, marker="o", ms=3.2, label=LAB["R"]), Line2D([], [], color=ORANGE, lw=1.1, marker="^", ms=3.2, label=r"$\mathcal{D}$ rules"),
                   Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)), label="SCL-2, late start")],
          loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=True, framealpha=0.92, edgecolor=GRID, handlelength=2.2, borderpad=0.3)
fig.tight_layout(pad=0.3); save(fig, EXTRA_FIG)

# ---- Fig. 2 (v7.10: one panel, FER against C_f; the FER against the SNR repeated Table I, annotation 27)
YT = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
fig, ax = plt.subplots(figsize=(3.45, 1.52)); xlim = (1.2, 8.6)        # v7.10: 0.1 in lower for the five-page limit
for s in (1.5, 2.0):
    for ru in ("D0.3", "Ds", "R"):
        d = f3["c"][f"{s:g}|{ru}"]; ax.plot(d["x"], d["fer"], ms=3.0, lw=1.0, mew=0.8, **STY[ru])
    d = f3["c"][f"{s:g}|Ds|H"]; ax.plot(d["x"], d["fer"], color=ORANGE, marker="v", ms=3.0, lw=1.0, mew=0.8, mfc="white", ls=(0, (1, 1.2)))
    for Lz, mk in ((2, "D"), (4, "X")):
        d = f3["c"].get(f"{s:g}|SCL-{Lz}")
        if d:
            ax.plot(d["x"], d["fer"], mk, color=INK, ms=3.6 if Lz == 2 else 4.4, mew=0.8 if Lz == 2 else 0.4, mfc="white" if Lz == 2 else INK, ls="none", zorder=4)
# v7.11 (annotations 22, 25): FER of the ideal ranker, E_floor / J on this stream: a level, because E_floor bounds the FER and not the count
for s, (yt_, va_) in ((1.5, (0.920, "top")), (2.0, (1.085, "bottom"))):
    yi = f3["c"][f"{s:g}|ideal"]["fer"][0]; ax.axhline(yi, color=INK2, lw=0.7, ls=(0, (5, 1.6)), zorder=1)
    ax.text(xlim[1] - 0.15, yi * yt_, "ideal ranker", fontsize=6.1, color=INK2, ha="right", va=va_)
ax.set_yscale("log"); ax.set_xlim(*xlim); ax.set_ylim(0.0085, 0.33); ax.set_xlabel(r"$C_{\mathrm{f}}$ (SPE)"); ax.set_ylabel("Frame error rate")
ax.set_yticks(YT); ax.set_yticklabels([f"{t:g}" for t in YT]); ax.minorticks_off(); grid(ax, "major")       # every point lies between two labelled ticks
ax.text(xlim[1] - 0.15, 0.235, "1.5 dB", fontsize=6.3, color=INK2, ha="right"); ax.text(xlim[1] - 0.15, 0.0091, "2.0 dB", fontsize=6.3, color=INK2, ha="right")
H = [Line2D([], [], ms=3.2, lw=1.0, mew=0.8, label=LAB["D0.3"], **STY["D0.3"]), Line2D([], [], ms=3.2, lw=1.0, mew=0.8, label=LAB["Ds"], **STY["Ds"]),
     Line2D([], [], color=ORANGE, marker="v", ms=3.0, lw=1.0, mew=0.8, mfc="white", ls=(0, (1, 1.2)), label=LAB["Ds"] + ", " + GH_),
     Line2D([], [], ms=3.2, lw=1.0, mew=0.8, label=LAB["R"], **STY["R"]),
     Line2D([], [], color=INK, ls="none", marker="D", ms=3.0, mew=0.8, mfc="white", label="SCL-2"), Line2D([], [], color=INK, ls="none", marker="X", ms=4.0, mew=0.4, label="SCL-4")]
fig.legend(handles=H, loc="upper center", ncol=3, frameon=False, handlelength=2.1, columnspacing=1.0, labelspacing=0.25, bbox_to_anchor=(0.5, 1.012), fontsize=6.1)
fig.subplots_adjust(left=0.118, right=0.985, bottom=0.215, top=0.80)
save(fig, FIGS[0])

# ---- Fig. 3 (v7.10: asymmetric delta-method intervals; equal expected C_f also for the three further codes)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.45, 1.44), sharey=True, gridspec_kw=dict(width_ratios=[4.0, 1.45], wspace=0.06))
for a_ in (ax, bx):
    a_.axhspan(0, 30, color=ORANGE, alpha=0.07, lw=0); a_.axhspan(-30, 0, color=AQUA, alpha=0.09, lw=0); a_.axhline(0, color=INK, lw=0.6)
    a_.yaxis.grid(True, lw=0.3, color=GRID); a_.set_axisbelow(True)
EB = lambda v, k: [[v[k] - v[k + "_lo"]], [v[k + "_hi"] - v[k]]]
off = (-0.36, -0.27, -0.18, -0.09)
for j, s in enumerate(SNRS):
    for i in range(4):
        v = fr["runs"][f"{s:g}|{i + 1}"]
        ax.errorbar(j + off[i], v["eqT"], yerr=EB(v, "eqT"), fmt="o", ms=3.0, mfc="white", mec=INK, mew=0.8, ecolor=INK, elinewidth=0.6, capsize=0)
        ax.errorbar(j - off[3 - i], v["eqB"], yerr=EB(v, "eqB"), fmt="s", ms=2.8, mfc=INK, mec=INK, mew=0.8, ecolor=INK, elinewidth=0.6, capsize=0)
YL = (-9, 26)
assert all(YL[0] < v[k] < YL[1] for d_ in (fr["runs"], fr["codes"]) for v in d_.values() for k in ("eqT_lo", "eqT_hi", "eqB_lo", "eqB_hi"))
ax.set_xticks(range(4)); ax.set_xticklabels([f"{s:.1f}" for s in SNRS]); ax.set_xlim(-0.55, 3.55); ax.set_ylim(*YL); ax.tick_params(axis="x", length=0)
ax.set_ylabel("Relative FER\ndifference " + r"$\delta$ (%)", linespacing=1.0, labelpad=1.0); ax.set_xlabel(r"SNR $\gamma$ (dB)")
for j, ck in enumerate(("512,256", "1024,256", "1024,768")):
    v = fr["codes"][ck]
    bx.errorbar(j - 0.13, v["eqT"], yerr=EB(v, "eqT"), fmt="o", ms=3.0, mfc="white", mec=INK, mew=0.8, ecolor=INK, elinewidth=0.6, capsize=0)
    bx.errorbar(j + 0.13, v["eqB"], yerr=EB(v, "eqB"), fmt="s", ms=2.8, mfc=INK, mec=INK, mew=0.8, ecolor=INK, elinewidth=0.6, capsize=0)
bx.set_xticks(range(3)); bx.set_xticklabels(["512,\n256", "1024,\n256", "1024,\n768"], fontsize=5.9, linespacing=0.95); bx.set_xlim(-0.6, 2.6); bx.tick_params(axis="both", length=0)
bx.set_xlabel(r"Code $(N,K)$", labelpad=1.0)
ax.text(-0.47, YL[1] - 1.0, r"$\mathcal{R}$ worse", fontsize=6.3, color=INK2, va="top", ha="left"); ax.text(1.5, YL[0] + 0.7, r"$\mathcal{R}$ better", fontsize=6.3, color=INK2, va="bottom", ha="center")
ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec=INK, mew=0.8, label=r"equal $T$"),
                   Line2D([], [], ls="none", marker="s", ms=2.8, mfc=INK, mec=INK, mew=0.8, label=r"equal $\mathrm{E}[C_{\mathrm{f}}]$")],
          loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=True, framealpha=0.92, edgecolor=GRID, handletextpad=0.2, borderpad=0.3)
fig.subplots_adjust(left=0.155, right=0.995, bottom=0.335, top=0.985)
for a_, t in ((ax, "a"), (bx, "b")):                                        # panel labels below the axis labels, on one baseline
    bb = a_.get_position(); fig.text((bb.x0 + bb.x1) / 2, 0.012, f"({t})", fontsize=7.5, color=INK, va="bottom", ha="center")
save(fig, FIGS[1])
# ---- Fig. 4 (v7.10: locked stream of EXP-027)
fig, ax = plt.subplots(figsize=(3.45, 1.40))
CL = (("miss", G1, None, "miss"), ("multi", G2, None, "multi"), ("ml0", G3, None, r"ML$_0$"), ("rank", VIOLET, "////", "rank"), ("pm", YELLOW, None, "PM"), ("harm", RED, "\\\\\\\\", "harm"))
y = 0.0; yt, yl = [], []
XR = max(fb[f"{s:g}"][lab]["total"] / fb[f"{s:g}"]["floor"] for s in SNRS for lab in ("D0.3", "Ds", "R"))
y = 0.0; yt, yl = [], []
for s in SNRS:
    g = fb[f"{s:g}"]; fl = g["floor"]
    ax.text(-0.335, y + 0.78, f"{s:.1f} dB\n{fl}", fontsize=6.3, color=INK, va="center", ha="center", linespacing=1.1)
    for lab in ("D0.3", "Ds", "R"):
        left = 0.0
        for k, col, hat, _ in CL:
            v = g[lab]["classes"][k] / fl
            ax.barh(y, v, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.5, hatch=hat); left += v
        ax.text(left + 0.012, y, f"{g[lab]['total']}", fontsize=6.2, color=INK, va="center", ha="left")
        yt.append(y); yl.append(LAB[lab].replace(" (ranker)", "")); y += 0.78
    y += 0.42
ax.axvline(1.0, color=INK, lw=0.7, zorder=3)
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=5.4); ax.set_ylim(y - 0.42 - 0.78 + 0.5, -0.5); ax.set_xlim(0, max(1.97, XR + 0.2));          # v7.10: room for the count label of the longest bar ax.tick_params(axis="y", length=0, pad=2)
ax.set_xlabel(r"Frame errors relative to the floor $E_{\mathrm{floor}}$"); ax.xaxis.grid(True, lw=0.3, color=GRID); ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="white", lw=0.5, label=l) for _, c, h, l in CL], loc="lower center", bbox_to_anchor=(0.40, 0.985), ncol=6, frameon=False,
          handlelength=1.3, handleheight=0.8, columnspacing=0.9, handletextpad=0.4, fontsize=6.4, borderaxespad=0.1)
fig.subplots_adjust(left=0.205, right=0.995, bottom=0.225, top=0.895); save(fig, FIGS[2])

print(f"wrote {len(FILES)} files in {OUT} and {len(FIGS)} figures in {FIGDIR}; {len(V)} numbers defined")

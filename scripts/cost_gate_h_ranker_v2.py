"""EXP-025b (09/12/2026, ledger C-112) — operation count of the ranker R behind gate H, second correction, and the break-even activation
rates against the SCL-2 count with a late-started second path (DERIVED).

Supervisor's comments on P01 v7.8:
  (Table II, row "R with gate H: mean, count")  "the logistic gate computes order statistics, gate H only finds the minimum. Check whether the
      cost of selecting the 24 positions of smallest |LLR| is missing when the ranker is used with gate H."
  (Sec. IV, "Starting the second path ... 2.36 SPE")  "add SCL-2 at 2.36 SPE to Fig. 2 or analyse its effect on the break-even activation rate."

Finding for the first comment (code read again: polarlib/features.py, build_candidates_v2): the pool of R is made of the 24 positions of
smallest |Lambda|, the 8 of smallest M_0.3, and a back-fill with the next-smallest |Lambda| where the two sets overlap, then re-sorted by
|Lambda|. In the worst case the pool is the 32 positions of smallest |Lambda|, so R needs the 32 smallest leaf magnitudes in order.
  - Behind the logistic gate they are a by-product of the gate: its quantiles use sel(K, K/2 + 1), which leaves the K/2 + 1 smallest
    magnitudes in order on every frame. Counted once (version 3, cost_unit_weight.py) - correct.
  - Behind gate H only the minimum exists. Version 3 charged nothing; EXP-025 (cost_gate_h_ranker.py) added the mean and the count below 1
    (2K - 1 operations) but NOT the selection. This script adds sel(K, 32) = (K - 1) + 31*ceil(log2 K) comparisons per activated frame.
    The K - 1 comparisons of the gate's minimum are not assumed to be reusable (a linear scan keeps no tournament tree), which is the
    conservative choice: the count of R behind gate H can only be overstated by it, by at most K - 1 = 511 operations per activation.
The DSCF rules use no order statistic of |Lambda| and are unchanged.

    python3 scripts/cost_gate_h_ranker_v2.py --tag 20261209     -> results/review_checks/cost_gate_h_ranker_N1024_K512_20261209.json  (new file)
"""
from __future__ import annotations
import argparse, itertools, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "code"))
import cost_unit_weight as cu
import cost_gate_h_ranker as g1

OUT = ROOT / "results" / "review_checks"
POOL = cu.C_POOL


def pool_items(K):
    return [("R behind gate H: the 32 positions of smallest leaf magnitude, in order (24 + up to 8 back-fill)", "cmp", cu.select_cmp(K, POOL), "sel(K, 32)")]


def act_items_h2(rule, N, K, T):
    it = g1.act_items_h(rule, N, K, T)
    return it + pool_items(K) if rule == "R" else it


def gated_cf_h2(rule, N, K, T, a, w=cu.UNIT):
    S = cu.S_of(N); unit = w["node"] * S
    return ((1 + a * T) * (w["node"] * S + w["pm"] * N) + cu.wsum(cu.gate_items("H", N, K), w) + a * cu.wsum(act_items_h2(rule, N, K, T), w)) / unit


def breakeven_h2(rule, N, K, T, target, w=cu.UNIT):
    c0 = gated_cf_h2(rule, N, K, T, 0.0, w); c1 = gated_cf_h2(rule, N, K, T, 1.0, w)
    return (target - c0) / (c1 - c0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
    N, K, T = 1024, 512, 4; S = cu.S_of(N)
    out = OUT / f"cost_gate_h_ranker_N{N}_K{K}_{a.tag}.json"; assert not out.exists(), f"{out.name} đã có: không ghi đè"
    old = json.loads((OUT / "cost_unit_weight_N1024_K512_20261201.json").read_text(encoding="utf-8"))
    v1 = json.loads((OUT / "cost_gate_h_ranker_N1024_K512_20261204.json").read_text(encoding="utf-8"))
    A4 = json.loads((OUT / "analysis_20261201.json").read_text(encoding="utf-8"))
    from polarlib import construct_ga
    info, _, _ = construct_ga(N, K, 2.0, K / N)
    scl2 = cu.scl_cf(N, K, 2); scl2_late = cu.scl_cf(N, K, 2, info=info, late=True)
    assert abs(scl2 - v1["breakeven_against_scl2"]["scl2"]) < 1e-12 and abs(scl2_late - old["unit_weights"]["scl2_late"]) < 1e-12
    PR = sum(c for _, _, c, _ in cu.act_items("R", N, K, T)); PR1 = sum(c for _, _, c, _ in g1.act_items_h("R", N, K, T)); PR2 = sum(c for _, _, c, _ in act_items_h2("R", N, K, T))
    PD = sum(c for _, _, c, _ in cu.act_items("D", N, K, T)); sel = cu.select_cmp(K, POOL)
    assert PR == v1["P_R_T4"]["behind_logistic_gate"] == 15045 and PR1 == v1["P_R_T4"]["behind_gate_H"] == PR + 2 * K - 1 and PR2 == PR1 + sel and sel == (K - 1) + 31 * 9 == 790
    assert sum(c for _, _, c, _ in act_items_h2("D", N, K, T)) == PD == old["unit_weights"]["P_D_T4"]
    be = dict(L12_D=cu.breakeven("L12", "D", N, K, T, scl2), L12_R=cu.breakeven("L12", "R", N, K, T, scl2), H_D=breakeven_h2("D", N, K, T, scl2), H_R=breakeven_h2("R", N, K, T, scl2))
    be_late = dict(L12_D=cu.breakeven("L12", "D", N, K, T, scl2_late), L12_R=cu.breakeven("L12", "R", N, K, T, scl2_late), H_D=breakeven_h2("D", N, K, T, scl2_late), H_R=breakeven_h2("R", N, K, T, scl2_late))
    ob = old["unit_weights"]["breakeven"]
    assert abs(be["L12_D"] - ob["L12_D"]) < 1e-12 and abs(be["L12_R"] - ob["L12_R"]) < 1e-12 and abs(be["H_D"] - ob["H_D"]) < 1e-12
    assert abs(g1.breakeven_h("R", N, K, T, scl2) - v1["breakeven_against_scl2"]["H_R_with_frame_statistics"]) < 1e-12 and be["H_R"] < v1["breakeven_against_scl2"]["H_R_with_frame_statistics"]
    grid = (0.5, 1.0, 2.0); bes = []
    for combo in itertools.product(grid, repeat=5):
        w = dict(node=1.0, **dict(zip(("pm", "mac", "cmp", "add", "lut"), combo))); bes.append(breakeven_h2("R", N, K, T, cu.scl_cf(N, K, 2, w), w))
    pts = {}
    for s in ("1.5", "2", "2.5", "3"):
        g = A4["points"][s]["P4_gates"]; row = {}
        for gate in ("Hr", "Ha"):
            act = g[gate]["activation"]; row[gate] = dict(activation=act, C_f_T={})
            for Tt in range(1, 9):
                unc = cu.gated_cf("H", "R", N, K, Tt, act); c1 = g1.gated_cf_h("R", N, K, Tt, act); c2 = gated_cf_h2("R", N, K, Tt, act)
                assert abs(unc - g[gate]["R"]["C_f_T"][str(Tt)]) < 1e-9 and abs(c1 - v1["points"][s][gate]["C_f_T"][str(Tt)]["with_frame_statistics"]) < 1e-12
                assert abs(c2 - c1 - act * sel / S) < 1e-12
                row[gate]["C_f_T"][str(Tt)] = dict(as_in_exp024=unc, with_frame_statistics=c1, with_frame_statistics_and_pool_selection=c2)
            for Tt in range(1, 9):                                                                          # DSCF rules behind gate H: unchanged
                assert abs(gated_cf_h2("D", N, K, Tt, act) - g[gate]["Da"]["C_f_T"][str(Tt)]) < 1e-9
        pts[s] = row
    res = dict(purpose="EXP-025b: operation count of the ranker R behind gate H with the selection of its candidate pool, and break-even activation rates against both SCL-2 counts",
               classification="DERIVED - normalized unit-weight operation count; a formula, not a measurement; not area, energy or latency",
               schema_version="cost-gate-h-ranker-2", N=N, K=K, T=T, S=S, supersedes="cost_gate_h_ranker_N1024_K512_20261204.json for the combination (gate H, rule R) only",
               finding="behind gate H the 32 positions of smallest leaf magnitude that the candidate pool of R needs are no by-product of the gate; EXP-025 charged the frame "
                       "mean and the count below 1 (2K - 1) but not this selection, sel(K, 32) = 790 comparisons per activated frame",
               not_assumed="reuse of the K - 1 comparisons of the minimum of gate H (would lower the selection to 31*ceil(log2 K) = 279)",
               pool_selection=[dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in pool_items(K)],
               P_D_T4=PD, P_R_T4=dict(behind_logistic_gate=PR, behind_gate_H_exp025=PR1, behind_gate_H=PR2, frame_statistics=2 * K - 1, pool_selection=sel,
                                      behind_logistic_gate_sc=PR / S, behind_gate_H_exp025_sc=PR1 / S, behind_gate_H_sc=PR2 / S),
               scl2=dict(all_paths_from_the_first_bit=scl2, second_path_from_the_first_information_bit=scl2_late, first_information_position_1based=int(info[0]) + 1),
               breakeven_against_scl2=be, breakeven_against_scl2_late_start=be_late,
               breakeven_H_R_exp025=v1["breakeven_against_scl2"]["H_R_with_frame_statistics"],
               breakeven_H_R_over_243_weightings=dict(min=min(bes), max=max(bes), combos=len(bes)), points=pts)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"P_R(T=4) behind gate H: {PR1} -> {PR2} (+{sel}); {PR1 / S:.3f} -> {PR2 / S:.3f} SPE")
    print("break-even against SCL-2 (%.3f SPE): " % scl2 + ", ".join(f"{k} {100 * v:.2f} %" for k, v in be.items()) + f"   [H_R was {100 * res['breakeven_H_R_exp025']:.2f} %]")
    print("break-even against SCL-2 with a late second path (%.3f SPE): " % scl2_late + ", ".join(f"{k} {100 * v:.2f} %" for k, v in be_late.items()))
    print(f"H_R over 243 weightings: {100 * min(bes):.1f}..{100 * max(bes):.1f} %")
    for s in pts:
        r = pts[s]["Hr"]["C_f_T"]; print(f"  {s} dB Hr: a = {pts[s]['Hr']['activation']:.4f}; C_f(R, T=4) {r['4']['with_frame_statistics']:.4f} -> {r['4']['with_frame_statistics_and_pool_selection']:.4f}")
    print("# saved", out.name)


if __name__ == "__main__":
    main()

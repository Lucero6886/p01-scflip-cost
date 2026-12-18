"""EXP-025b, second file (09/12/2026, ledger C-112) — are the orderings stated in Sec. IV of P01 kept when SCL-2 starts its second path at
the first information bit (2.36 SPE instead of 2.55 SPE)?   DERIVED, a formula, not a measurement.

Supervisor's comment on P01 v7.8 (Sec. IV): the conclusion must not rest only on the implementation that carries L paths from the first bit.
For the activation rates of Table I (2.0 dB: logistic gate, gate H at the validation threshold) and for the 243 weightings in which each of the
five non-node weights is 0.5, 1 or 2, this script counts in how many weightings
    SCL-2 < D rule with the logistic gate,   D rule with gate H < SCL-2,   R with gate H < SCL-2
for both SCL-2 counts, and gives the range of the four break-even activation rates against the late-start count.

    python3 scripts/cost_scl2_late_orderings.py --tag 20261209   -> results/review_checks/cost_scl2_late_orderings_N1024_K512_20261209.json (new)
"""
from __future__ import annotations
import argparse, itertools, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "code"))
import cost_unit_weight as cu
import cost_gate_h_ranker_v2 as g2

OUT = ROOT / "results" / "review_checks"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
    N, K, T = 1024, 512, 4
    out = OUT / f"cost_scl2_late_orderings_N{N}_K{K}_{a.tag}.json"; assert not out.exists(), f"{out.name} đã có: không ghi đè"
    A4 = json.loads((OUT / "analysis_20261201.json").read_text(encoding="utf-8"))
    from polarlib import construct_ga
    info, _, _ = construct_ga(N, K, 2.0, K / N)
    acts = {s: dict(L12=A4["points"][s]["P4_gates"]["L0"]["activation"], H=A4["points"][s]["P4_gates"]["Hr"]["activation"]) for s in ("1.5", "2", "2.5", "3")}
    grid = (0.5, 1.0, 2.0); rows = []
    for combo in itertools.product(grid, repeat=5):
        w = dict(node=1.0, **dict(zip(("pm", "mac", "cmp", "add", "lut"), combo)))
        r = dict(w=w, scl2=cu.scl_cf(N, K, 2, w), scl2_late=cu.scl_cf(N, K, 2, w, info, True))
        for s in acts:
            r[s] = dict(L12_D=cu.gated_cf("L12", "D", N, K, T, acts[s]["L12"], w), L12_R=cu.gated_cf("L12", "R", N, K, T, acts[s]["L12"], w),
                        H_D=g2.gated_cf_h2("D", N, K, T, acts[s]["H"], w), H_R=g2.gated_cf_h2("R", N, K, T, acts[s]["H"], w))
        r["be_late"] = dict(L12_D=cu.breakeven("L12", "D", N, K, T, r["scl2_late"], w), L12_R=cu.breakeven("L12", "R", N, K, T, r["scl2_late"], w),
                            H_D=g2.breakeven_h2("D", N, K, T, r["scl2_late"], w), H_R=g2.breakeven_h2("R", N, K, T, r["scl2_late"], w))
        rows.append(r)
    unit = next(r for r in rows if all(v == 1.0 for v in r["w"].values()))
    n = len(rows); cnt = lambda f: sum(1 for r in rows if f(r))
    order = {}
    for s in acts:
        order[s] = {ref: dict(scl2_below_L12_D=cnt(lambda r: r[ref] < r[s]["L12_D"]), scl2_below_L12_R=cnt(lambda r: r[ref] < r[s]["L12_R"]),
                              H_D_below_scl2=cnt(lambda r: r[s]["H_D"] < r[ref]), H_R_below_scl2=cnt(lambda r: r[s]["H_R"] < r[ref]),
                              L12_D_below_scl2=cnt(lambda r: r[s]["L12_D"] < r[ref]), L12_R_below_scl2=cnt(lambda r: r[s]["L12_R"] < r[ref]))
                    for ref in ("scl2", "scl2_late")}
    res = dict(purpose="EXP-025b: orderings of the gated decoders and SCL-2 for both SCL-2 counts, 243 weightings, activation rates of Table I (T = 4)",
               classification="DERIVED - normalized operation count; a formula, not a measurement; not area, energy or latency",
               N=N, K=K, T=T, combos=n, activation=acts,
               unit=dict(scl2=unit["scl2"], scl2_late=unit["scl2_late"], **{s: unit[s] for s in acts}, breakeven_late=unit["be_late"]),
               orderings=order,
               breakeven_late_range={k: dict(min=min(r["be_late"][k] for r in rows), max=max(r["be_late"][k] for r in rows)) for k in ("L12_D", "L12_R", "H_D", "H_R")},
               scl2_late_range=dict(min=min(r["scl2_late"] for r in rows), max=max(r["scl2_late"] for r in rows)),
               H_D_minus_scl2_late_at_2dB=dict(min=min(r["2"]["H_D"] - r["scl2_late"] for r in rows), max=max(r["2"]["H_D"] - r["scl2_late"] for r in rows)))
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("unit:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["unit"].items() if k in ("scl2", "scl2_late")}, {k: round(v, 4) for k, v in unit["2"].items()})
    for s in acts:
        print(s, json.dumps(order[s]))
    print("break-even against the late start:", {k: (round(100 * v["min"], 1), round(100 * v["max"], 1)) for k, v in res["breakeven_late_range"].items()})
    print("H_D - SCL-2(late) at 2.0 dB:", res["H_D_minus_scl2_late_at_2dB"])
    print("# saved", out.name)


if __name__ == "__main__":
    main()

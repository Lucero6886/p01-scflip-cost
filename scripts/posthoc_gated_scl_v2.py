"""EXP-030, count corrected (18/12/2026, ledger C-114; POST HOC, NOT pre-specified).

Why a second version. The supervisor's annotation 19 on P01 v7.10-update: Eq. (4) of the paper charges the PM update of the first SC
pass on EVERY frame, (1 + aT)(1 + N/S), whereas scripts/posthoc_gated_scl.py (12/12/2026) counted SCL-2 behind the same gate as
1 + gate + a * C_f(SCL-2), i.e. WITHOUT the PM update of the first pass. The two decoders were therefore counted with two
conventions, and the mixed comparison favoured gated SCL-2 by N/S per frame. This script repeats the analysis of the 12/12 script
from the same stored per-frame outcomes of EXP-023 and reports the count of gated SCL-2 under the convention of Eq. (4):

    C_f(gated SCL-2) = (1 + N/S) + gate/S + a * C_f(SCL-2)        [first SC pass with its PM update on every frame, not reused by
                                                                   SCL-2, which is run from the first bit with its full count]

It also keeps the 12/12 count (first pass without PM update) and gives a third, internally consistent alternative in which NEITHER
decoder updates the PM of the first pass on frames that are not activated (flip decoder: C_f - (1 - a) N/S; gated SCL-2: the 12/12
count), so that the three relative savings can be compared. No decoding is run and no error count changes: every error count,
activation rate and p-value is asserted equal to results/posthoc_gated_scl/analysis_20261212.json, which is NOT modified.

    py -3 scripts/posthoc_gated_scl_v2.py [tag] [out_dir]  -> results/posthoc_gated_scl/analysis_<tag>.json
                                                              (default tag 20261218; refuses to overwrite)
"""
from __future__ import annotations
import hashlib, json, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gate_control_study as g

TAG = "20261129"; V1 = g.ROOT / "results" / "posthoc_gated_scl" / "analysis_20261212.json"
OUTD = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else g.ROOT / "results" / "posthoc_gated_scl"
OUTF = OUTD / f"analysis_{sys.argv[1] if len(sys.argv) > 1 else '20261218'}.json"
close = lambda x, y: abs(x - y) <= 1e-9 * max(abs(x), abs(y), 1e-300)


def main():
    assert not OUTF.exists(), f"{OUTF.name} exists: not overwriting"
    v1 = json.loads(V1.read_text(encoding="utf-8"))
    res = dict(experiment="EXP-030 (count corrected, annotation 19 of review round 5)",
               classification="POST HOC (not pre-specified); stored per-frame outcomes of EXP-023 only",
               count_convention=dict(
                   flip="Eq. (4) of the paper: (1 + a T)(1 + N/S) + (gate + a P(T))/S",
                   gated_scl2="(1 + N/S) + gate/S + a * C_f(SCL-2): first SC pass WITH its PM update on every frame, as in Eq. (4); "
                              "SCL-2 is run from the first bit with its full count and does not reuse the SC pass",
                   v1_20261212="1 + gate/S + a * C_f(SCL-2): first pass without PM update (mixed with Eq. (4) for the flip decoder)",
                   lazy_pm_both="neither decoder updates the PM of the first pass on frames that are not activated: "
                                "flip C_f - (1 - a) N/S against the count of 12/12 for gated SCL-2"),
               points={})
    for key in "BCDE":
        c = g.CFG[key]; N, K = c["code"]; prep, gates = g.load_gates(N, K, TAG); hs = prep["hstar"]; S = g.S_of(N)
        A = json.loads((g.OUT / f"analysis_{key}_{TAG}.json").read_text(encoding="utf-8")); scl = A["scl2_C_f"]
        tbs = json.loads((g.OUT / f"thresholds_by_snr_N{N}_K{K}_{TAG}.json").read_text(encoding="utf-8"))["thresholds"]
        for s in g.snrs_of(N, K)[2:]:
            f = pathlib.Path(str(g.OUT / f"frames_{key}_snr{s:g}_{TAG}".replace(".", "p")) + ".npz"); z = np.load(f); n = int(z["frames"])
            gn = [str(x) for x in z["gates"]]; sidx = z["sup_idx"]; m = sidx.size
            wrong = np.unpackbits(z["wrong"])[:n].astype(bool)
            al = {x: prep["alpha_by_snr"][x][f"{s:g}"]["best_alpha"] for x in gn}

            def w4(a):                                                 # gated output at T = 4 for alpha a, spread to all n frames
                w_ = np.repeat(wrong[:, None], g.T_A, axis=1); w_[sidx] = np.unpackbits(z[f"wm_{a:g}"], axis=0)[:m].astype(bool); return w_[:, 3]
            ws = np.unpackbits(np.load(c["scl"][s])["wrong"])[:n].astype(bool)
            aS = np.zeros(n, bool); aS[sidx[z["score_H"] > tbs[f"{s:g}"]["Hstar"]["thr"]]] = True
            flipS = np.where(aS, w4(al[hs]), wrong); gscl = np.where(aS, ws, wrong); a = float(aS.mean())
            pt = A["points"][f"{s:g}"]
            assert int(flipS.sum()) == pt["snr_threshold"][hs]["fe"] and int(ws.sum()) == pt["scl2"]["fe"]
            c_flip = g.cf(N, K, gates[hs].ops, a, g.T_MAIN); assert abs(c_flip - pt["snr_threshold"][hs]["C_f"]) < 1e-12
            c_v1 = 1 + gates[hs].ops / S + a * scl                     # the count of 12/12: no PM update on the first pass
            c_gscl = c_v1 + N / S                                      # convention of Eq. (4): PM update of the first pass on every frame
            c_flip_lazy = c_flip - (1 - a) * N / S                     # alternative: PM of the first pass only on activated frames
            k = f"{N},{K}|{s:g}"; o = v1["points"][k]                  # nothing but the count may differ from the 12/12 file
            q = g.mcn(flipS, gscl); q2 = g.mcn(gscl, ws)
            assert o["frames"] == n and abs(o["activation"] - a) < 1e-15 and o["flip"]["fe"] == int(flipS.sum()) and o["scl2"]["fe"] == int(ws.sum())
            assert o["gated_scl2"]["fe"] == int(gscl.sum()) and abs(o["gated_scl2"]["C_f"] - c_v1) < 1e-12 and abs(o["flip"]["C_f"] - c_flip) < 1e-12
            assert close(o["flip_vs_gated_scl2"]["p"], q["p"]) and close(o["gated_scl2_vs_scl2"]["p"], q2["p"])     # floating point of another platform
            assert c_gscl < c_flip and c_v1 < c_flip_lazy              # gated SCL-2 has the lower count under each consistent convention
            res["points"][k] = dict(cfg=key, N=N, K=K, snr=s, frames=n, activation=a, S=S, gate_ops=gates[hs].ops, scl2=dict(fe=int(ws.sum()), C_f=scl),
                                    flip=dict(fe=int(flipS.sum()), C_f=c_flip, C_f_lazy_first_pm=c_flip_lazy),
                                    gated_scl2=dict(fe=int(gscl.sum()), C_f=c_gscl, C_f_v1_20261212=c_v1, first_pass_pm=N / S),
                                    count_saving_vs_flip=dict(eq4_convention=1 - c_gscl / c_flip, v1_mixed_20261212=1 - c_v1 / c_flip,
                                                              lazy_pm_both=1 - c_v1 / c_flip_lazy),
                                    flip_vs_gated_scl2=q, gated_scl2_vs_scl2=q2)
    P = res["points"]; ks = list(P); assert len(ks) == 8 and ks == list(v1["points"])
    adj = g.holm([P[k]["flip_vs_gated_scl2"]["p"] for k in ks]); res["holm_flip_vs_gated_scl2"] = dict(zip(ks, adj))
    assert all(close(res["holm_flip_vs_gated_scl2"][k], v1["holm_flip_vs_gated_scl2"][k]) for k in ks)
    rng = lambda name: [min(P[k]["count_saving_vs_flip"][name] for k in ks), max(P[k]["count_saving_vs_flip"][name] for k in ks)]
    res["count_saving_range"] = {name: rng(name) for name in ("eq4_convention", "v1_mixed_20261212", "lazy_pm_both")}
    res["inputs_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(g.OUT.glob(f"analysis_[BCDE]_{TAG}.json"))}
    res["inputs_sha256"][V1.name] = hashlib.sha256(V1.read_bytes()).hexdigest()
    assert all(res["inputs_sha256"][k_] == v_ for k_, v_ in v1["inputs_sha256"].items())
    OUTD.mkdir(parents=True, exist_ok=True); OUTF.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k in ks:
        v = P[k]; cs = v["count_saving_vs_flip"]
        print(f"{k}: a {v['activation']:.4f} | flip {v['flip']['fe']} @ {v['flip']['C_f']:.3f} | gated SCL-2 {v['gated_scl2']['fe']} @ {v['gated_scl2']['C_f']:.3f}"
              f" (12/12: {v['gated_scl2']['C_f_v1_20261212']:.3f}) | saving Eq.(4) {100 * cs['eq4_convention']:.1f} % | 12/12 {100 * cs['v1_mixed_20261212']:.1f} %"
              f" | lazy PM in both {100 * cs['lazy_pm_both']:.1f} %")
    r = res["count_saving_range"]
    print("# count of gated SCL-2 below the gated flip decoder: " + "; ".join(f"{n_} {100 * r[n_][0]:.1f}-{100 * r[n_][1]:.1f} %" for n_ in r))
    print("# every error count, activation rate and p-value equals analysis_20261212.json; saved", OUTF.name)


if __name__ == "__main__":
    main()

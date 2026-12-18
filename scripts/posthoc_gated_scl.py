"""EXP-030 (POST HOC, 12/12/2026, after the referee-style review of P01 v7.10; NOT pre-specified).

Reads only the stored per-frame outcomes of EXP-023 (results/gate_control, configurations B-E, the two highest SNRs of each
code) and answers two questions that EXP-023 did not pre-specify:
  1. SCL-2 behind the same gate: run SCL-2 only on the frames that gate H (per-SNR tau of addendum 2) activates and keep the
     SC estimate otherwise. Error indicator = act ? SCL-2 : SC. Count = 1 (SC pass, no PM needed) + gate + a * C_f(SCL-2), the
     full SCL-2 count of the paper (the late start would lower it further, so the comparison is conservative for the claim
     that gated SCL-2 has the lower count).
  2. Gate H with the pooled tau against the logistic gate G12, both with the per-SNR alpha (D_s) and T = 4 (exact McNemar).
No decoding is run. Every count that EXP-023 already reports is recomputed and asserted equal.

    py -3 scripts/posthoc_gated_scl.py [tag]   -> results/posthoc_gated_scl/analysis_<tag>.json (default tag 20261212; refuses to overwrite)
"""
from __future__ import annotations
import hashlib, json, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gate_control_study as g

TAG = "20261129"; OUTD = g.ROOT / "results" / "posthoc_gated_scl"; OUTF = OUTD / f"analysis_{sys.argv[1] if len(sys.argv) > 1 else '20261212'}.json"


def main():
    assert not OUTF.exists(), f"{OUTF.name} exists: not overwriting"
    res = dict(experiment="EXP-030", classification="POST HOC (not pre-specified); stored per-frame outcomes of EXP-023 only", points={})
    for key in "BCDE":
        c = g.CFG[key]; N, K = c["code"]; prep, gates = g.load_gates(N, K, TAG); hs = prep["hstar"]; S = g.S_of(N)
        A = json.loads((g.OUT / f"analysis_{key}_{TAG}.json").read_text(encoding="utf-8")); scl = A["scl2_C_f"]
        tbs = json.loads((g.OUT / f"thresholds_by_snr_N{N}_K{K}_{TAG}.json").read_text(encoding="utf-8"))["thresholds"]
        for s in g.snrs_of(N, K)[2:]:
            f = pathlib.Path(str(g.OUT / f"frames_{key}_snr{s:g}_{TAG}".replace(".", "p")) + ".npz"); z = np.load(f); n = int(z["frames"])
            gn = [str(x) for x in z["gates"]]; sidx = z["sup_idx"]; m = sidx.size
            wrong = np.unpackbits(z["wrong"])[:n].astype(bool); act = np.unpackbits(z["act"], axis=0)[:n].astype(bool)
            al = {x: prep["alpha_by_snr"][x][f"{s:g}"]["best_alpha"] for x in gn}

            def w4(a):                                                 # gated output at T = 4 for alpha a, spread to all n frames
                w_ = np.repeat(wrong[:, None], g.T_A, axis=1); w_[sidx] = np.unpackbits(z[f"wm_{a:g}"], axis=0)[:m].astype(bool); return w_[:, 3]
            ws = np.unpackbits(np.load(c["scl"][s])["wrong"])[:n].astype(bool)
            aP = act[:, gn.index(hs)]; aS = np.zeros(n, bool); aS[sidx[z["score_H"] > tbs[f"{s:g}"]["Hstar"]["thr"]]] = True
            flipS = np.where(aS, w4(al[hs]), wrong); flipP = np.where(aP, w4(al[hs]), wrong); g12 = np.where(act[:, gn.index("G12")], w4(al["G12"]), wrong)
            gscl = np.where(aS, ws, wrong); a = float(aS.mean())
            pt = A["points"][f"{s:g}"]                                # reproduction of what EXP-023 reports
            assert int(flipS.sum()) == pt["snr_threshold"][hs]["fe"] and int(flipP.sum()) == pt["pairs"][f"Q2|{hs}|T4|SCL2"]["fe_a"]
            assert int(g12.sum()) == pt["pairs"]["Q2|G12|T4|SCL2"]["fe_a"] and int(ws.sum()) == pt["scl2"]["fe"]
            c_flip = g.cf(N, K, gates[hs].ops, a, g.T_MAIN); c_gscl = 1 + gates[hs].ops / S + a * scl
            assert abs(c_flip - pt["snr_threshold"][hs]["C_f"]) < 1e-12 and c_gscl < c_flip
            res["points"][f"{N},{K}|{s:g}"] = dict(cfg=key, N=N, K=K, snr=s, frames=n, activation=a, scl2=dict(fe=int(ws.sum()), C_f=scl),
                                                  flip=dict(fe=int(flipS.sum()), C_f=c_flip), gated_scl2=dict(fe=int(gscl.sum()), C_f=c_gscl),
                                                  flip_vs_gated_scl2=g.mcn(flipS, gscl), gated_scl2_vs_scl2=g.mcn(gscl, ws),
                                                  pooledH_vs_G12=g.mcn(flipP, g12))
    P = res["points"]; ks = list(P)
    for fam, lab in (("flip_vs_gated_scl2", "holm_flip_vs_gated_scl2"), ("pooledH_vs_G12", "holm_pooledH_vs_G12")):
        adj = g.holm([P[k][fam]["p"] for k in ks]); res[lab] = dict(zip(ks, adj))
    assert len(ks) == 8
    res["inputs_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(g.OUT.glob(f"analysis_[BCDE]_{TAG}.json"))}
    OUTD.mkdir(parents=True, exist_ok=True); OUTF.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k in ks:
        v = P[k]; q = v["flip_vs_gated_scl2"]
        print(f"{k}: a {v['activation']:.4f} | flip {v['flip']['fe']} @ {v['flip']['C_f']:.3f} | gated SCL-2 {v['gated_scl2']['fe']} @ {v['gated_scl2']['C_f']:.3f}"
              f" | SCL-2 {v['scl2']['fe']} | p {q['p']:.2g} holm {res['holm_flip_vs_gated_scl2'][k]:.2g} | pooled H vs G12 {v['pooledH_vs_G12']['fe_a']}:{v['pooledH_vs_G12']['fe_b']}"
              f" holm {res['holm_pooledH_vs_G12'][k]:.2g}")
    print("# saved", OUTF)


if __name__ == "__main__":
    main()

"""EXP-028 (12/12/2026): equal expected C_f for the three further codes and delta-method intervals of delta = F_A/F_B - 1.
Protocol, written before the runs: results/eqcf_codes/PROTOCOL_EXP028_20261212.md (its SHA-256 is in every result file).

    py -3 scripts/eqcf_codes.py run --tag 20261212        # three codes, same frames as EXP-021, per-frame outcomes saved
    py -3 scripts/eqcf_codes.py analyse --tag 20261212    # intervals for Fig. 2 (a) and (b) of v7.10, late-start SCL-2 counts
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, time, pathlib, platform
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from polarlib import construct_ga
import cost_unit_weight as cu
from regime_study import load_config, run_point

OUT = ROOT / "results" / "eqcf_codes"; RS = ROOT / "results" / "regime_study"; RC = ROOT / "results" / "review_checks"
PROTOCOL = OUT / "PROTOCOL_EXP028_20261212.md"
CODES = {(512, 256): (2.0, 1, 100000, 0.5, "N512_K256_20261128.csv"),
         (1024, 256): (1.5, 1, 100000, 0.4, "N1024_K256_20261201_a04.csv"),
         (1024, 768): (3.0, 1, 100000, 0.5, "N1024_K768_20261128_a05.csv")}
DESIGN = {(1024, 512): 2.0, (512, 256): 2.0, (1024, 256): 1.5, (1024, 768): 3.0}
CLASSES = ("err_miss", "err_multi", "err_ml0", "err_rank", "err_pm", "err_harm")


def proto_hash():
    return hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()


def run(tag):
    for (N, K), (snr, idx, n, alpha, ref) in CODES.items():
        cfg = load_config(N, K); cfg["ranker_a"] = None
        assert cfg["ranker"].param_count() == 289 and int(cfg["z"]["C"]) == 32, (N, K)
        t0 = time.perf_counter()
        rows, _, meta, fr = run_point(N, K, snr, n, idx, cfg, alpha, True)
        old = {(r["method"], int(r["T"])): r for r in csv.DictReader(open(RS / ref, newline="", encoding="utf-8")) if abs(float(r["snr"]) - snr) < 1e-9}
        bad = 0
        for r in rows:
            o = old[(r["method"], r["T"])]
            bad += int(o["fe_end"]) != r["fe_end"] or any(int(o[c]) != r[c] for c in CLASSES) or abs(float(o["activation_rate"]) - r["activation_rate"]) > 1e-12
        assert bad == 0, f"({N},{K}): {bad} rows differ from {ref} - STOP (protocol section 2)"
        np.savez_compressed(OUT / f"frames_N{N}_K{K}_{tag}.npz", protocol_sha256=proto_hash(), snr=snr, alpha=alpha, activation=meta["activation_rate"], **fr)
        print(f"({N},{K}) {snr:g} dB: {len(rows)} rows reproduce {ref}; {time.perf_counter() - t0:.0f} s", flush=True)


def lnrr(A, B):
    """A, B: per-frame values (A in {0,1}, B in [0,1]). RR = mean A / mean B; delta-method interval of delta = RR - 1."""
    J = A.size; fa, fb = float(A.mean()), float(B.mean())
    se = float((A / fa - B / fb).std(ddof=1) / math.sqrt(J)); r = fa / fb
    return dict(rel=r - 1, lo=r * math.exp(-1.959964 * se) - 1, hi=r * math.exp(1.959964 * se) - 1, se_log=se, fe_a=int(round(A.sum())), fer_b=fb)


def mix(wa, WB, ca, cb):
    """as review_checks.mixture: B mixes T' and T'+1 so that its expected C_f equals ca."""
    Tl = max(T for T in range(1, 9) if cb[T - 1] <= ca + 1e-12)
    th, Th = (0.0, 8) if Tl == 8 else ((ca - cb[Tl - 1]) / (cb[Tl] - cb[Tl - 1]), Tl + 1)
    B = th * WB[:, Th - 1] + (1 - th) * WB[:, Tl - 1]; A = wa.astype(np.float64)
    d = A - B; se = float(d.std(ddof=1) / math.sqrt(d.size)); z = float(d.mean()) / se
    return dict(T_low=Tl, theta=th, p=math.erfc(abs(z) / math.sqrt(2)), **lnrr(A, B))


def compare(wR4, WD, a, N, K):
    """R with T = 4 against D_s: equal T and equal expected C_f (logistic gate)."""
    eqT = lnrr(wR4.astype(np.float64), WD[:, 3].astype(np.float64))
    eqB = mix(wR4, WD.astype(np.float64), cu.gated_cf("L12", "R", N, K, 4, a), [cu.gated_cf("L12", "D", N, K, T, a) for T in range(1, 9)])
    return eqT, eqB


def analyse(tag):
    import review_checks as rc
    A4 = json.loads((RC / "analysis_20261201.json").read_text(encoding="utf-8"))
    res = dict(purpose="EXP-028: equal expected C_f for the three further codes; delta-method intervals of delta (Fig. 3)", tag=tag,
               protocol_sha256=proto_hash(), interval="exp(ln RR +- 1.96 se) - 1, se = sd(A/F_A - B/F_B)/sqrt(J)", runs={}, codes={}, scl2_late={})
    for s in (1.5, 2.0, 2.5, 3.0):                                   # Fig. 3(a): (1024,512), four training runs, frames of EXP-024
        Pt = rc.Point(s, "20261201")
        for g in ("L0", "L1", "L2", "L3"):
            a = float(Pt.gates[g].mean()); wR = Pt.outcome(g, Pt.rule_of("R", g), 4)[0]
            WD = np.stack([Pt.outcome(g, Pt.rule_of("Ds", g), T)[0] for T in range(1, 9)], axis=1)
            eqT, eqB = compare(wR, WD, a, 1024, 512); ref = A4["points"][f"{s:g}"]["P1_replicas"][g]
            assert abs(eqT["rel"] - ref["eqT_R_vs_Ds"]["rel_diff"]) < 1e-12 and abs(eqB["rel"] - ref["eqB_C_f_R_vs_Ds"]["rel_diff"]) < 1e-12, (s, g)
            assert abs(eqB["theta"] - ref["eqB_C_f_R_vs_Ds"]["theta"]) < 1e-12 and abs(eqB["p"] - ref["eqB_C_f_R_vs_Ds"]["p"]) < 1e-9
            res["runs"][f"{s:g}|{g}"] = dict(activation=a, eqT=eqT, eqB=eqB)
            print(f"{s:g} dB {g}: eqT {100 * eqT['rel']:+.1f} [{100 * eqT['lo']:+.1f}, {100 * eqT['hi']:+.1f}]  eqB {100 * eqB['rel']:+.1f} [{100 * eqB['lo']:+.1f}, {100 * eqB['hi']:+.1f}]", flush=True)
    for (N, K), (snr, idx, n, alpha, ref) in CODES.items():          # Fig. 3(b): the three further codes
        z = np.load(OUT / f"frames_N{N}_K{K}_{tag}.npz"); J = int(z["frames"])
        WD = np.unpackbits(z["wrong_dscf_a"], axis=0)[:J].astype(bool); WR = np.unpackbits(z["wrong_nn2"], axis=0)[:J].astype(bool)
        a = float(np.unpackbits(z["act"])[:J].mean()); assert abs(a - float(z["activation"])) < 1e-12
        eqT, eqB = compare(WR[:, 3], WD, a, N, K)
        old = {(r["method"], int(r["T"])): int(r["fe_end"]) for r in csv.DictReader(open(RS / ref, newline="", encoding="utf-8")) if abs(float(r["snr"]) - snr) < 1e-9}
        assert int(WR[:, 3].sum()) == old[("nn2", 4)] and all(int(WD[:, T - 1].sum()) == old[("dscf_a", T)] for T in range(1, 9))
        res["codes"][f"{N},{K}"] = dict(snr=snr, alpha=alpha, frames=J, activation=a, eqT=eqT, eqB=eqB)
        print(f"({N},{K}) {snr:g} dB: eqT {100 * eqT['rel']:+.1f} [{100 * eqT['lo']:+.1f}, {100 * eqT['hi']:+.1f}]  eqB {100 * eqB['rel']:+.1f} [{100 * eqB['lo']:+.1f}, {100 * eqB['hi']:+.1f}] T'={eqB['T_low']} theta={eqB['theta']:.3f} p={eqB['p']:.2g}", flush=True)
    for (N, K), de in DESIGN.items():                                # late-start SCL-2 count of the four codes
        info, _, _ = construct_ga(N, K, de, K / N)
        res["scl2_late"][f"{N},{K}"] = dict(design=de, scl2=cu.scl_cf(N, K, 2), scl2_late=cu.scl_cf(N, K, 2, cu.UNIT, info, True), first_info=int(info[0]))
    assert abs(res["scl2_late"]["1024,512"]["scl2_late"] - json.loads((RC / "cost_unit_weight_N1024_K512_20261201.json").read_text(encoding="utf-8"))["unit_weights"]["scl2_late"]) < 1e-12
    res["env"] = dict(python=platform.python_version(), numpy=np.__version__)
    (OUT / f"analysis_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"# saved analysis_{tag}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "analyse")); ap.add_argument("--tag", required=True)
    args = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    run(args.tag) if args.cmd == "run" else analyse(args.tag)

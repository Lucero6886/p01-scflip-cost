#!/usr/bin/env python3
"""Review round 5, annotation 15 (18/12/2026, ledger C-114): does Platt scaling change which frames the logistic gate activates?

The gate of the paper activates a frame when sigmoid(a*z + b) > eta, where z is the logit of the logistic model, (a, b) the Platt
coefficients fitted on the validation set and eta the threshold of smallest (weighted) activation rate that detects >= 99 % of the
validation error frames (eval_selective_v2.prep_detector). For a > 0 this is the threshold z > (logit(eta) - b)/a on the raw logit.
This script (i) lists the Platt slope of every gate used in the paper, (ii) recomputes (a, b, eta) of the (1024,512) gate from the stored
validation frames, (iii) applies the same 99 % rule directly to the raw logits, without any calibration, and (iv) counts the stored
validation and test frames on which the two gates decide differently. Nothing is trained and no existing file is modified.

    py -3 scripts/gate_platt_invariance.py <tag> [out_dir]   ->  results/review_checks/gate_platt_invariance_N1024_K512_<tag>.json
                                                                 (refuses to overwrite)
"""
import glob, json, pathlib, platform, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "scripts"))
from src.neural.failure_detector import LogisticDetector, fit_platt, _sigmoid
from src.utils.sc_error_dataset import load_split

N, K, SNRS = 1024, 512, (1.5, 2.0, 2.5)
D = ROOT / "results" / "sc_error_dataset"
tag = sys.argv[1]
OUTDIR = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "review_checks"
f = OUTDIR / f"gate_platt_invariance_N{N}_K{K}_{tag}.json"
assert not f.exists(), f"{f.name} exists: choose another tag"


def split(name):
    X, y, w = [], [], []
    for s in SNRS:
        ds = load_split(D, N, K, s, name)
        X.append(ds.features); y.append(ds.frame_error.astype(float)); w.append(ds.sample_weight)
    return map(np.concatenate, (X, y, w))


det, meta = LogisticDetector.load(ROOT / "results" / "failure_detector" / f"lr_N{N}.npz")
Xv, yv, wv = split("val"); zv = det.logits(Xv)
a, b = fit_platt(zv, yv, wv); pv = _sigmoid(a * zv + b)                 # the fit weights each frame by its sample_weight
best = None
for eta in np.unique(np.round(pv, 6)):                                   # the rule of eval_selective_v2.prep_detector, verbatim
    act = pv > eta; rec = wv[act & (yv == 1)].sum() / wv[yv == 1].sum()
    if rec >= 0.99:
        cand = (float(wv[act].sum() / wv.sum()), float(eta)); best = cand if best is None or cand < best else best
eta = best[1]
stored = json.loads((ROOT / "results" / "selective_v2" / "selective_sweep.meta.json").read_text(encoding="utf-8"))[f"N{N}"]
z_thr_platt = float((np.log(eta / (1 - eta)) - b) / a)                  # the same gate written as a threshold on the raw logit

bestz = None                                                            # the same 99 % rule on the raw logits: no calibration, no rounding
for t in np.unique(zv):
    act = zv > t; rec = wv[act & (yv == 1)].sum() / wv[yv == 1].sum()
    if rec >= 0.99:
        cand = (float(wv[act].sum() / wv.sum()), float(t)); bestz = cand if bestz is None or cand < bestz else bestz
z_thr_raw = bestz[1]


def compare(name, X, y, w):
    z = det.logits(X); ap = _sigmoid(a * z + b) > eta; az = z > z_thr_raw
    return dict(split=name, stored_frames=int(len(y)), sc_failures=int((y == 1).sum()), stored_correct_frames=int((y == 0).sum()),
                weight_sum=float(w.sum()), activated_platt=int(ap.sum()), activated_raw_logit=int(az.sum()),
                frames_decided_differently=int((ap != az).sum()), weight_decided_differently=float(w[ap != az].sum()),
                failures_decided_differently=int(((ap != az) & (y == 1)).sum()),
                weighted_activation_platt=float(w[ap].sum() / w.sum()), weighted_activation_raw_logit=float(w[az].sum() / w.sum()),
                recall_platt=float(w[ap & (y == 1)].sum() / w[y == 1].sum()), recall_raw_logit=float(w[az & (y == 1)].sum() / w[y == 1].sum()))


res = [compare("val", Xv, yv, wv)]
Xt, yt, wt = split("test"); res.append(compare("test", Xt, yt, wt))

slopes = {"selective_v2/selective_sweep.meta.json N1024 (gate of the paper)": stored["platt_a"]}
for p in sorted(glob.glob(str(ROOT / "results" / "review_checks" / "models" / "rep[123]" / "gate.json"))) + \
         sorted(glob.glob(str(ROOT / "results" / "regime_study" / "models" / "*" / "gate.json"))):
    slopes[str(pathlib.Path(p).relative_to(ROOT / "results")).replace("\\", "/")] = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))["platt_a"]

out = dict(purpose="annotation 15 of review round 5: Platt scaling and the set of activated frames", N=N, K=K, snrs=list(SNRS), tag=tag,
           platt_fit_weights="inverse stored fraction of the correct frames (sample_weight of the stored validation frames); eval_selective_v2.prep_detector",
           platt_refit=dict(a=a, b=b, eta=eta, val_weighted_activation=best[0]),
           platt_stored=dict(a=stored["platt_a"], b=stored["platt_b"], eta=stored["eta"]),
           refit_equals_stored=dict(a=abs(a - stored["platt_a"]) < 1e-9, b=abs(b - stored["platt_b"]) < 1e-9, eta=eta == stored["eta"]),
           threshold_on_raw_logit=dict(from_platt_and_eta=z_thr_platt, from_99pct_rule_on_raw_logits=z_thr_raw,
                                       val_logits_strictly_between=int(((zv > min(z_thr_platt, z_thr_raw)) & (zv <= max(z_thr_platt, z_thr_raw))).sum())),
           comparison=res, platt_slopes=slopes, all_slopes_positive=all(v > 0 for v in slopes.values()),
           min_slope=min(slopes.values()), max_slope=max(slopes.values()),
           env=dict(python=platform.python_version(), numpy=np.__version__))
OUTDIR.mkdir(parents=True, exist_ok=True)
f.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("platt_refit", "platt_stored", "refit_equals_stored", "threshold_on_raw_logit", "all_slopes_positive", "min_slope", "max_slope")}))
for r in res:
    print(r)
print("saved", f.name)

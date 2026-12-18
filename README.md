# Reproduction package: On the Cost and Limits of Neural-Assisted CRC-Free SC-Flip Polar Decoding

This repository holds the code, frozen data, trained models and analysis scripts behind every number, table and
figure of the letter *On the Cost and Limits of Neural-Assisted CRC-Free SC-Flip Polar Decoding* (submitted to
IEEE Communications Letters). The manuscript itself is not included.

## Contents

| Path | What it is |
|---|---|
| `code/polarlib/` | Polar code library: GA construction, encoder, BPSK/AWGN channel, SC, SCL, DSCF metric, flip decoding |
| `code/tests/` | Unit tests (run each file directly; no test framework needed) |
| `src/` | Dataset, decoder baseline and quantized-model code used by the scripts |
| `scripts/` | One script per experiment of the paper (see below) |
| `results/` | Frozen datasets, trained models, per-frame outcomes and analysis files (JSON/CSV/NPZ) |
| `paper/tools/make_v711.py` | Generates every number (`numbers_v711.tex`), both tables and the data of all figures from `results/` |
| `paper/manuscripts/`, `paper/figures/` | The files that generator produced for the submitted version |
| `configs/`, `docs/CONVENTIONS.md` | Simulation configurations and the technical conventions (in Vietnamese; summarized below) |
| `MANIFEST.json` | Size and SHA-256 of every file |
| `VERIFY.json` | Result of the self-check run on this package before release |

## Requirements

Python 3.11 or later with `numpy>=1.26`, `scipy>=1.11` and `matplotlib>=3.8` (`code/requirements.txt`).
The package was built and checked with Python 3.14, NumPy 2.5 and SciPy 1.18 on Windows.

```bash
pip install -r code/requirements.txt
```

## Checking the package

```bash
# 1. unit tests
cd code && for t in tests/test_*.py; do python "$t"; done && cd ..

# 2. regenerate every number, table and figure datum of the paper from results/
python paper/tools/make_v711.py results /tmp/p01_check
#    then compare /tmp/p01_check/numbers_v711.tex, table1_v711.tex, table2_v711.tex and figdata_v711.json
#    with the files in paper/manuscripts/ (floating-point values may differ in the last digit across platforms)
```

The scripts in `scripts/` rerun the simulations themselves. Each script states its command line, seeds and output
files in its header. A full rerun of the simulations takes many CPU hours; the analysis steps run in minutes.

## Experiments and scripts

| Paper content | Scripts |
|---|---|
| Frozen SC error dataset, gate and ranker training | `collect_sc_errors.py`, `train_failure_detector.py`, `train_corrector_v2.py`, `extra_config_train.py` |
| Error budget, tuned DSCF baseline, SCL on the same frames | `regime_study.py`, `alpha_validation_by_snr.py`, `scl_same_stream.py`, `scl_stream.py`, `scl_fast.py` |
| Threshold gate H against the learned gates, four codes | `gate_control_study.py` |
| Operation count and its sensitivity | `review_checks.py`, `cost_unit_weight.py`, `cost_gate_h_ranker_v2.py`, `cost_scl2_late_orderings.py` |
| SCL cross-checks | `scl_xcheck.py`, `scl_tie_diagnosis.py`, `scl_double_pm_baseline.py`, `xcheck_sc_external.py` |
| Locked confirmation stream | `confirm_stream.py` |
| Ranker against tuned DSCF at equal expected count, four codes | `eqcf_codes.py`, `ranker_per_snr.py` |
| SCL-2 behind the same gate (post hoc) | `posthoc_gated_scl_v2.py` (count of the paper), `posthoc_gated_scl.py` (earlier count) |
| Platt scaling leaves the gate decisions unchanged | `gate_platt_invariance.py` |
| This package | `make_release_p01.py` |

Pre-specified protocols are stored next to their results (`results/**/PROTOCOL_*.md` with SHA-256 files).

## Conventions (summary of `docs/CONVENTIONS.md`)

- Natural index order without bit reversal, `x = u F^{(x)n}`, frozen bits zero; GA construction at a design Eb/N0 of 2.0 dB.
  The codes are standalone polar codes, not the 5G NR sequence.
- BPSK (0 -> +1), real AWGN; Eb is counted on the data bits; channel LLR = 2y/sigma^2 with the true sigma.
- SC uses the exact boxplus; CRC-free acceptance picks the candidate of smallest path metric.
- FER is reported only with at least 100 frame errors and with 95 % Clopper-Pearson intervals.
- Every random stream is seeded; bit-exact reproduction needs the same seed and batch size (both recorded in the outputs).

Comments and log messages in the code are partly in Vietnamese.

## License

See `LICENSE`.

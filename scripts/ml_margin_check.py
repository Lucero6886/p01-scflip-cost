"""EXP-025 (04/12/2026) — biên của các lỗi kiểu ML: từ được chấp nhận có metric NHỎ HƠN HẲN từ phát, hay chỉ BẰNG?

Nhận xét của người hướng dẫn về P01 v7.4 (câu "so an ML decoder does not recover them either"): khi hai từ mã có cùng
likelihood, bộ giải mã ML vẫn có thể chọn đúng tuỳ quy tắc phá hoà; phải tách trường hợp metric nhỏ hơn hẳn và metric bằng nhau.

Script chỉ ĐỌC các mảng từng khung đã lưu của EXP-024 (results/review_checks/frames_snr*_20261201.npz, luồng 91001, mã
(1024,512)); không giải mã lại. Với mỗi (cổng, luật, T) và mỗi khung lỗi thuộc ba loại ML0, PM, harm, tính
    biên = MC(từ phát) − MC(từ được chấp nhận),   MC = −1/2 · Σ_j L_j s_j  tính ở float64 trên chính từ mã
(MC nhỏ hơn = gần y hơn = likelihood lớn hơn). biên > 0: bộ giải mã ML cũng sai ở khung đó; biên = 0: hoà.
Đồng thời kiểm định nghĩa ML0 của mã (m0 < mt − TOL) không bỏ sót khung nào nằm trong dải ±TOL.

    python3 scripts/ml_margin_check.py --tag 20261204        → results/review_checks/ml_margin_20261204.json
"""
from __future__ import annotations
import argparse, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import review_checks as rc

SRC_TAG = "20261201"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
    res = dict(purpose="EXP-025: margins of the ML-type frame errors (classes ML0, PM, harm): strictly smaller metric or equal metric",
               source=f"results/review_checks/frames_snr*_{SRC_TAG}.npz (EXP-024, stream 91001, (1024,512)); no decoding is repeated",
               margin="channel metric of the transmitted word minus channel metric of the accepted word, float64, on the codewords",
               tol_of_ml0_definition=rc.TOL, points={}, classification="MEASURED (derived from stored per-frame outcomes)")
    tot = dict(frames=0, nonpositive=0, below_1e_3=0); gmin = np.inf; band = 0; cand_ml0 = 0
    for snr in (1.5, 2.0, 2.5, 3.0):
        p = rc.Point(snr, SRC_TAG); pt = {}
        corr = p.wrong0 & p.g1                                              # khung mà lượt lật đúng bit lỗi đầu cho ra từ phát
        d0 = (p.mt - p.m0)[corr]; inband = int((np.abs(d0) <= rc.TOL).sum()); band += inband; cand_ml0 += int(corr.sum())
        pt["single_flip_correctable_frames"] = int(corr.sum()); pt["frames_with_abs_gap_first_pass_vs_transmitted_within_tol"] = inband
        pt["smallest_abs_gap_first_pass_vs_transmitted"] = float(np.abs(d0).min())
        for gate in ("L0", "Hr"):
            aU = p.gates[gate][p.U]
            for name in ("D0.3", "D0.5", "R"):
                ru = p.rule_of(name, gate if gate.startswith("L") else "L0"); L = p.L[ru]
                for T in range(1, 9):
                    PM = L["PM"][:, :1 + T]; MC = L["MC"][:, :1 + T]; sel = np.argmin(PM, axis=1); rows = np.arange(PM.shape[0])
                    nw = L["BAD"][rows, sel]; in_list = L["pos"] < T; ok1 = p.wrong0 & p.g1 & ~p.ob
                    ml = aU & nw & (p.ob | (ok1 & in_list) | ~p.wrong0)      # ML0, PM, harm (đúng các loại của Point.outcome)
                    W, c, *_ = p.outcome(gate, ru, T)
                    assert int(ml.sum()) == c["ml0"] + c["pm"] + c["harm"], (snr, gate, name, T)
                    m = (p.mt - MC[rows, sel])[ml]
                    r = dict(ml_type_errors=int(ml.sum()), ml0=c["ml0"], pm=c["pm"], harm=c["harm"], margin_nonpositive=int((m <= 0).sum()),
                             margin_below_1e_3=int((m < 1e-3).sum()), smallest_margin=float(m.min()) if m.size else None)
                    pt[f"{gate}_{name}_T{T}"] = r
                    tot["frames"] += r["ml_type_errors"]; tot["nonpositive"] += r["margin_nonpositive"]; tot["below_1e_3"] += r["margin_below_1e_3"]
                    if m.size:
                        gmin = min(gmin, float(m.min()))
        res["points"][f"{snr:g}"] = pt
        print(f"  {snr} dB: correctable {pt['single_flip_correctable_frames']}, within tol {inband}, smallest |gap| {pt['smallest_abs_gap_first_pass_vs_transmitted']:.3e}", flush=True)
    res["summary"] = dict(ml_type_error_instances=tot["frames"], margin_nonpositive=tot["nonpositive"], margin_below_1e_3=tot["below_1e_3"], smallest_margin=gmin,
                          single_flip_correctable_frames=cand_ml0, first_pass_vs_transmitted_within_tol=band,
                          settings="gates L0 (logistic, the paper's model) and Hr (threshold 2.99); rules D0.3, D0.5, R; T = 1..8; four SNRs")
    out = rc.OUT / f"ml_margin_{a.tag}.json"; out.write_text(json.dumps(res, indent=1), encoding="utf-8"); print(json.dumps(res["summary"], indent=1)); print("# saved", out.name)


if __name__ == "__main__":
    main()

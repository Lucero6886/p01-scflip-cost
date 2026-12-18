"""Độ phủ lỗi-đầu của metric DSCF theo α, TÁCH THEO SNR, trên khung lỗi KIỂM ĐỊNH đã qua cổng (EXP-021, 28/11/2026).

Không chạy bộ giải mã: chỉ đọc tập kiểm định đóng băng (results/sc_error_dataset, split "val") và cổng đóng băng.
Tiêu chí như regime_study.pick_alpha: trung bình độ phủ @1, 2, 4, 8. Dùng để giải thích vì sao một α chung
(chọn trên tập gộp, 59,6 % khung lỗi ở SNR thấp nhất) tốt ở SNR thấp mà kém ở SNR cao.

    python3 scripts/alpha_validation_by_snr.py --tag 20261128                 # (1024, 512), tập đóng băng
    python3 scripts/alpha_validation_by_snr.py --tag 20261128 --N 1024 --K 768  # mã bổ sung: sinh lại tập kiểm định
Kết quả (tệp MỚI): results/regime_study/alpha_validation_by_snr_N1024_K512_<tag>.json
"""
from __future__ import annotations
import argparse, json, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from regime_study import load_config, pick_alpha, ALPHA_GRID, dscf_order, OUT
from src.neural.failure_detector import _sigmoid
from src.utils.sc_error_dataset import load_split


def extra(N, K, tag):
    """Mã bổ sung: sinh lại ĐÚNG tập kiểm định của extra_config_train.py (hạt giống [51002, N, K, i]) rồi tách theo SNR."""
    import json as _json
    from extra_config_train import simulate, VAL_FR
    from regime_study import MODELS
    g = _json.loads((MODELS / f"N{N}_K{K}" / "gate.json").read_text(encoding="utf-8")); cfg = load_config(N, K)
    res = dict(purpose="first-error coverage of the DSCF metric by alpha, per validation SNR (EXP-021)", N=N, K=K,
               criterion="mean of coverage@{1,2,4,8} on gated validation error frames", grid=list(ALPHA_GRID), by_snr={},
               note="validation streams regenerated with the seeds of extra_config_train.py")
    A_all, F_all = [], []
    for i, (s, f) in enumerate(zip(g["train_snrs"], VAL_FR)):
        X, y, A, F = simulate(N, K, g["design_ebn0_db"], s, f, [51002, N, K, i])
        keep = _sigmoid(cfg["pa"] * cfg["det"].logits(X[y]) + cfg["pb"]) > cfg["eta"]
        best, tab = pick_alpha(A[keep], F[keep]); A_all.append(A[keep]); F_all.append(F[keep])
        res["by_snr"][f"{s:g}"] = dict(gated_error_frames=int(keep.sum()), best_alpha=best, mean_coverage={str(k): v for k, v in tab.items()})
        print(f"({N},{K}) {s} dB: {int(keep.sum())} khung, α tốt nhất {best}: " + " ".join(f"{k}:{v:.3f}" for k, v in tab.items()))
    best, tab = pick_alpha(np.concatenate(A_all), np.concatenate(F_all))
    assert abs(best - g["alpha_tuned"]) < 1e-9, (best, g["alpha_tuned"])       # tái lập đúng α gộp đã lưu
    res["pooled_best_alpha"] = best
    (OUT / f"alpha_validation_by_snr_N{N}_K{K}_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"# saved alpha_validation_by_snr_N{N}_K{K}_{tag}.json (pooled {best})")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    ap.add_argument("--N", type=int, default=1024); ap.add_argument("--K", type=int, default=512); args = ap.parse_args()
    if (args.N, args.K) != (1024, 512):
        return extra(args.N, args.K, args.tag)
    N, K = 1024, 512
    cfg = load_config(N, K); D = ROOT / "results" / "sc_error_dataset"
    res = dict(purpose="first-error coverage of the DSCF metric by alpha, per validation SNR (EXP-021)", N=N, K=K,
               criterion="mean of coverage@{1,2,4,8} on gated validation error frames", grid=list(ALPHA_GRID), by_snr={})
    for s in (1.5, 2.0, 2.5):
        ds = load_split(D, N, K, s, "val"); m = ds.frame_error == 1
        A = ds.dec_llr_abs_info[m].astype(np.float32); F = np.argmax(ds.error_vector[m], axis=1); X = ds.features[m]
        keep = _sigmoid(cfg["pa"] * cfg["det"].logits(X) + cfg["pb"]) > cfg["eta"]
        best, tab = pick_alpha(A[keep], F[keep])
        c4 = {str(al): float((dscf_order(A[keep], al)[:, :4] == F[keep][:, None]).any(axis=1).mean()) for al in ALPHA_GRID}
        res["by_snr"][f"{s:g}"] = dict(gated_error_frames=int(keep.sum()), best_alpha=best,
                                       mean_coverage={str(k): v for k, v in tab.items()}, coverage_at_4=c4)
        print(f"{s} dB: {int(keep.sum())} khung, α tốt nhất {best}, độ phủ@4 theo α: " + " ".join(f"{k}:{v:.3f}" for k, v in c4.items()))
    (OUT / f"alpha_validation_by_snr_N{N}_K{K}_{args.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"# saved alpha_validation_by_snr_N{N}_K{K}_{args.tag}.json")


if __name__ == "__main__":
    main()

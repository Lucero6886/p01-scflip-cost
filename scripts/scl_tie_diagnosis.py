"""EXP-025 (04/12/2026) — vì sao 2 trong 60 000 lượt giải mã SCL (nhân chính xác) chọn đường khác đường có metric kênh nhỏ nhất.

Nhận xét của người hướng dẫn về P01 v7.4 (mục "in all but 2 of 60 000 decodings"): phải tìm nguyên nhân của hai trường hợp
lệch, kiểm độ chính xác số học, phép cộng dồn path metric (PM) và phép chọn đường trước khi dùng SCL làm đối chứng.

Phép kiểm cũ (scl_xcheck.py --identity, EXP-024 P6b): với mỗi khung, so argmin của PM (float32, do bộ giải mã cộng dồn) với
argmin của metric kênh MC = -1/2 * sum_j L_j s_j tính ở float64 trên từ mã của từng đường còn sống. 2 trên 60 000 lượt khác nhau.

Script này chạy lại ĐÚNG năm điểm đó với ba biến thể số học của CÙNG một thuật toán (bản sao của scl_fast.SCLDecoderLazy.decode
với kiểu số là tham số; biến thể f32/f32 phải trùng từng bit với lớp gốc — có assert):
    f32/f32  LLR float32, PM float32        (bộ giải mã dùng trong bài)
    f32/f64  LLR float32, PM cộng dồn float64
    f64/f64  LLR và PM đều float64
và ghi, với từng khung mà f32/f32 lệch: chỉ số khung, PM và MC của các đường, khoảng cách PM (và ulp của float32 tại giá trị
đó), khoảng cách MC, khoảng cách Hamming giữa hai từ mã, đường nào (nếu có) là từ mã phát, kết cục khung theo từng cách chọn.

    python3 scripts/scl_tie_diagnosis.py --point 2_L2 --tag 20261204       (một điểm; năm điểm: 2_L2 1.5_L2 3_L2 2_L4 1.5_L4)
    python3 scripts/scl_tie_diagnosis.py --merge --tag 20261204
Kết quả: results/external_xcheck/scl_tie_diagnosis_<điểm>_<tag>.json và scl_tie_diagnosis_<tag>.json. KHÔNG sửa tệp cũ nào.
"""
from __future__ import annotations
import argparse, json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from polarlib import encode
from polarlib.scl import _pen, _gather
from polarlib.sc import g_func, f_exact
from scl_fast import SCLDecoderLazy
from scl_xcheck import frames_of, channel_metric_x, N, K, OUT

POINTS = {"2_L2": (2.0, 2, 20000), "1.5_L2": (1.5, 2, 10000), "3_L2": (3.0, 2, 20000), "2_L4": (2.0, 4, 5000), "1.5_L4": (1.5, 4, 5000)}


def decode_dt(frozen, L, llr, dt_llr, dt_pm):
    """Bản sao của SCLDecoderLazy.decode (nhân chính xác) với kiểu số của LLR và của PM là tham số."""
    B, Nn = llr.shape; n = int(np.log2(Nn)); llr = llr.astype(dt_llr)
    P = [np.zeros((B, L, 1 << s), dtype=dt_llr) for s in range(n)]
    P.append(np.broadcast_to(llr[:, None, :], (B, L, Nn)).copy())
    LC = [None] + [np.zeros((B, L, 1 << (s - 1)), dtype=np.uint8) for s in range(1, n + 1)]
    PM = np.full((B, L), np.inf, dtype=dt_pm); PM[:, 0] = 0.0
    U = np.zeros((B, L, Nn), dtype=np.uint8); x_hat = None
    for i in range(Nn):
        if i == 0:
            for s in range(n, 0, -1):
                h = 1 << (s - 1); P[s - 1] = f_exact(P[s][:, :, :h], P[s][:, :, h:])
        else:
            z = (i & -i).bit_length() - 1; s0 = z + 1; h = 1 << (s0 - 1)
            P[s0 - 1] = g_func(P[s0][:, :, :h], P[s0][:, :, h:], LC[s0])
            for s in range(s0 - 1, 0, -1):
                h = 1 << (s - 1); P[s - 1] = f_exact(P[s][:, :, :h], P[s][:, :, h:])
        lam = P[0][:, :, 0]
        if frozen[i]:
            PM = (PM + _pen(lam, 0, True)).astype(dt_pm); u = np.zeros((B, L), dtype=np.uint8)
        else:
            cand = np.concatenate([PM + _pen(lam, 0, True), PM + _pen(lam, 1, True)], axis=1).astype(dt_pm)
            order = np.argsort(cand, axis=1, kind="stable")[:, :L]
            parent = (order % L).astype(np.int64); u = (order // L).astype(np.uint8)
            PM = np.take_along_axis(cand, order, axis=1)
            for s in range(1, n):
                if not (i >> (s - 1)) & 1:
                    P[s] = _gather(P[s], parent)
            for s in range(1, n + 1):
                if (i >> (s - 1)) & 1:
                    LC[s] = _gather(LC[s], parent)
            if i:
                U[:, :, :i] = _gather(U[:, :, :i], parent)
        U[:, :, i] = u
        c = u[:, :, None]; ii, s = i, 0
        while ii & 1:
            c = np.concatenate([LC[s + 1] ^ c, c], axis=2); ii >>= 1; s += 1
        if i < Nn - 1:
            LC[s + 1] = c
        else:
            x_hat = c
    return U, PM, x_hat


VARIANTS = (("f32_f32", np.float32, np.float32), ("f32_f64", np.float32, np.float64), ("f64_f64", np.float64, np.float64))


def run_point(key, tag):
    snr, L, n = POINTS[key]; info, frozen, bits, llr = frames_of(snr, n); frozen = np.asarray(frozen, dtype=bool)
    ref = SCLDecoderLazy(N, frozen, L); t0 = time.perf_counter()
    acc = {v: dict(argmin_disagreements=0, max_abs_dev=0.0, frame_errors=0, smallest_pm_gap=float("inf")) for v, _, _ in VARIANTS}
    cmpv = dict(selected_word_differs_f32f32_vs_f64f64=0, surviving_set_differs_f32f32_vs_f64f64=0, selected_word_differs_f32f32_vs_f32f64=0)
    cases = []
    for c in range(0, n, 1000):
        ll = llr[c:c + 1000]; ll64 = ll.astype(np.float64); B = ll.shape[0]; ar = np.arange(B); out = {}
        for v, dl, dp in VARIANTS:
            U, PM, X = decode_dt(frozen, L, ll, dl, dp); out[v] = (U, PM.astype(np.float64), X)
        if c == 0:                                              # biến thể f32/f32 phải là chính bộ giải mã của bài
            U0, PM0, X0 = ref.decode(ll)
            assert np.array_equal(U0, out["f32_f32"][0]) and np.array_equal(PM0.astype(np.float64), out["f32_f32"][1]) and np.array_equal(X0, out["f32_f32"][2])
        sel = {}
        for v, _, _ in VARIANTS:
            U, PM, X = out[v]; MC = channel_metric_x(X, ll64); a = acc[v]
            a["max_abs_dev"] = max(a["max_abs_dev"], float(np.abs((PM - PM[:, :1]) - (MC - MC[:, :1])).max()))
            ip, im = np.argmin(PM, axis=1), np.argmin(MC, axis=1); a["argmin_disagreements"] += int((ip != im).sum())
            a["frame_errors"] += int(np.any(U[ar, ip][:, info] != bits[c:c + B], axis=1).sum())
            s = np.sort(PM, axis=1); a["smallest_pm_gap"] = min(a["smallest_pm_gap"], float((s[:, 1] - s[:, 0]).min())); sel[v] = X[ar, ip]
            if v == "f32_f32":
                for b in np.nonzero(ip != im)[0]:
                    b = int(b); xt = encode(bits[c + b:c + b + 1], info, N)[0]; pm32 = PM[b]; mc = MC[b]
                    o64 = out["f64_f64"]; mc64 = channel_metric_x(o64[2][b:b + 1], ll64[b:b + 1])[0]
                    cases.append(dict(
                        frame_index=c + b, pm_float32=[float(x) for x in pm32], channel_metric_float64=[float(x) for x in mc],
                        argmin_pm=int(ip[b]), argmin_channel_metric=int(im[b]),
                        pm_gap_float32=float(abs(pm32[ip[b]] - pm32[im[b]])), float32_ulp_at_pm=float(np.spacing(np.float32(pm32[ip[b]]))),
                        channel_metric_gap=float(abs(mc[ip[b]] - mc[im[b]])),
                        hamming_distance_between_the_two_codewords=int((X[b, ip[b]] != X[b, im[b]]).sum()),
                        transmitted_word_among_surviving_paths=[bool(np.array_equal(X[b, l], xt)) for l in range(L)],
                        frame_error_with_pm_choice=bool(not np.array_equal(X[b, ip[b]], xt)), frame_error_with_channel_metric_choice=bool(not np.array_equal(X[b, im[b]], xt)),
                        f64_pm=[float(x) for x in o64[1][b]], f64_channel_metric=[float(x) for x in mc64],
                        f64_argmin_pm=int(np.argmin(o64[1][b])), f64_argmin_channel_metric=int(np.argmin(mc64)),
                        f64_selected_word_equals_f32_channel_metric_choice=bool(np.array_equal(o64[2][b, int(np.argmin(o64[1][b]))], X[b, im[b]])),
                        f32f64_argmin_pm=int(np.argmin(out["f32_f64"][1][b])),
                        f32f64_selected_word_equals_f32_channel_metric_choice=bool(np.array_equal(out["f32_f64"][2][b, int(np.argmin(out["f32_f64"][1][b]))], X[b, im[b]]))))
        cmpv["selected_word_differs_f32f32_vs_f64f64"] += int(np.any(sel["f32_f32"] != sel["f64_f64"], axis=1).sum())
        cmpv["selected_word_differs_f32f32_vs_f32f64"] += int(np.any(sel["f32_f32"] != sel["f32_f64"], axis=1).sum())
        a32 = np.sort(np.packbits(out["f32_f32"][2], axis=2).reshape(B, L, -1).view(np.dtype((np.void, N // 8))).reshape(B, L), axis=1)
        a64 = np.sort(np.packbits(out["f64_f64"][2], axis=2).reshape(B, L, -1).view(np.dtype((np.void, N // 8))).reshape(B, L), axis=1)
        cmpv["surviving_set_differs_f32f32_vs_f64f64"] += int(np.any(a32 != a64, axis=1).sum())
        print(f"  {key}: {c + B}/{n} khung, {time.perf_counter() - t0:.0f} s", flush=True)
    res = dict(purpose="EXP-025: cause of the argmin disagreements of the exact-kernel SCL decoder (three arithmetic variants of one algorithm)",
               point=key, snr=snr, L=L, frames=n, stream="default_rng([91001, 1024, grid index]), as scl_xcheck.frames_of", variants=acc, comparisons=cmpv,
               disagreeing_frames_f32_f32=cases, elapsed_s=round(time.perf_counter() - t0, 1), classification="MEASURED")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"scl_tie_diagnosis_{key.replace('.', 'p')}_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(dict(point=key, variants=acc, comparisons=cmpv, cases=len(cases))))


def merge(tag):
    pts = {k: json.loads((OUT / f"scl_tie_diagnosis_{k.replace('.', 'p')}_{tag}.json").read_text(encoding="utf-8")) for k in POINTS}
    old = json.loads((OUT / "scl_pm_identity_20261201.json").read_text(encoding="utf-8"))["points"]
    for k, p in pts.items():                                    # biến thể f32/f32 tái lập đúng phép kiểm cũ
        o = old[k]; a = p["variants"]["f32_f32"]
        assert (a["argmin_disagreements"], a["frame_errors"]) == (o["argmin_disagreements"], o["frame_errors"]) and abs(a["max_abs_dev"] - o["max_abs_dev"]) < 1e-12, k
    tot = lambda v, f: sum(p["variants"][v][f] for p in pts.values())
    summ = dict(decodings=sum(p["frames"] for p in pts.values()),
                variants={v: dict(argmin_disagreements=tot(v, "argmin_disagreements"), frame_errors=tot(v, "frame_errors"),
                                  max_abs_dev=max(p["variants"][v]["max_abs_dev"] for p in pts.values())) for v, _, _ in VARIANTS},
                comparisons={c: sum(p["comparisons"][c] for p in pts.values()) for c in next(iter(pts.values()))["comparisons"]},
                disagreeing_frames={k: p["disagreeing_frames_f32_f32"] for k, p in pts.items() if p["disagreeing_frames_f32_f32"]})
    res = dict(purpose="EXP-025: cause of the 2 argmin disagreements in 60 000 exact-mode SCL decodings (supervisor's comment on P01 v7.4)",
               reproduces="external_xcheck/scl_pm_identity_20261201.json (variant f32_f32: same disagreements, frame errors and deviation at all five points)",
               summary=summ, points={k: dict(variants=p["variants"], comparisons=p["comparisons"], frames=p["frames"]) for k, p in pts.items()}, classification="MEASURED")
    (OUT / f"scl_tie_diagnosis_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8"); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--point"); ap.add_argument("--merge", action="store_true"); ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    merge(a.tag) if a.merge else run_point(a.point, a.tag)

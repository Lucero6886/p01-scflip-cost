"""Nghiên cứu vùng vận hành (EXP-021, 28/11/2026): quét T = 1…8 kèm phân rã lỗi SÁU loại,
cho mã bất kỳ (N, K) — hai cấu hình đóng băng và các cấu hình bổ sung.

Khác `tsweep_equal_budget.py` (EXP-019) ở bốn điểm:
1. PHÂN RÃ LỖI ĐÚNG HƠN. Bản 27/11 viết "chỉ E_rank phụ thuộc luật chọn vị trí" — sai: thua PM
   và làm hỏng cũng phụ thuộc tập ứng viên. Nay tách phần KHÔNG phụ thuộc luật ra riêng:
       miss   SC sai, cổng không mở
       multi  lật đúng bit lỗi đầu tiên vẫn chưa ra khung đúng
       ml0    cứu được bằng một lần lật, nhưng CHÍNH LƯỢT GỐC có PM nhỏ hơn từ mã phát
              ⇒ lượt gốc luôn nằm trong danh sách nên không luật nào thắng được
     và phần PHỤ THUỘC luật (tập ứng viên):
       rank   từ mã phát thắng lượt gốc, nhưng bit lỗi đầu không nằm trong T vị trí thử
       pm     từ mã phát có trong danh sách nhưng thua một ỨNG VIÊN LẬT khác
       harm   SC vốn đúng, một ứng viên lật có PM nhỏ hơn
   sàn (floor) = miss + multi + ml0 = số lỗi của một luật lật-một-bit lý tưởng.
2. Thêm luật DSCF có α CHỈNH trên tập kiểm định (`dscf_a`) — đối chứng "ít tham số".
3. Lưu kết cục TỪNG KHUNG (đóng gói bit) để ghép cặp với SCL chạy trên cùng luồng.
4. Chạy được cho cấu hình bổ sung (mô hình do `extra_config_train.py` huấn luyện).

Luồng: cấu hình đóng băng dùng default_rng([91001, N, idx]) — ĐÚNG các khung của Bảng I;
cấu hình bổ sung dùng default_rng([91001, N, K, idx]). Lô 1000 (N=128: 3000).

    python3 scripts/regime_study.py --N 1024 --K 512 --snr 2.0 --tag 20261128 --save-frames
    python3 scripts/regime_study.py --N 512 --K 256 --snr 2.5 --frames 100000 --idx 1 --tag 20261128

Kết quả (tệp MỚI): results/regime_study/N<N>_K<K>_<tag>.csv, _pairs.csv, .meta.json,
N<N>_K<K>_snr<s>_<tag>_frames.npz.
"""
from __future__ import annotations

import argparse, csv, json, sys, time, pathlib, platform

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder
from polarlib.features import build_candidates_and_features_v2
from polarlib.flip_metrics import minllr_order, dscf_order, sequence_path_metric
from polarlib.mlp import MLPRanker
from polarlib.stats import PairedBinaryCounts, mcnemar_exact
from src.neural.failure_detector import LogisticDetector, _sigmoid
from collect_sc_errors import build_features as det_features, cp_ci

OUT = ROOT / "results" / "regime_study"
MODELS = OUT / "models"
FROZEN = {(1024, 512): [(1.5, 30000), (2.0, 150000), (2.5, 200000), (3.0, 400000)],
          (128, 64): [(1.5, 40000), (2.0, 60000), (2.5, 100000), (3.0, 200000), (3.5, 400000)]}
SEED, T_MAX, TOL = 91001, 8, 1e-6
ALPHA_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0)


def channel_metric(u_info, info, N, llr64):
    x = encode(u_info, info, N)
    return -0.5 * np.sum(llr64 * (1.0 - 2.0 * x.astype(np.float64)), axis=1)


def load_config(N, K):
    """Trả về dict: design, gate (det, a, b, eta), ranker, frozen-config?"""
    if (N, K) in FROZEN:
        det, _ = LogisticDetector.load(ROOT / "results" / "failure_detector" / f"lr_N{N}.npz")
        gm = json.loads((ROOT / "results" / "selective_v2" / "selective_sweep.meta.json").read_text(encoding="utf-8"))[f"N{N}"]
        ranker, z = MLPRanker.load(ROOT / "results" / "models" / f"corrector_v2_N{N}.npz")
        cfg = dict(design=2.0, det=det, pa=float(gm["platt_a"]), pb=float(gm["platt_b"]), eta=float(gm["eta"]),
                   ranker=ranker, z=z, frozen_cfg=True, alpha_tuned=None, ranker_a=None)
        d = MODELS / f"N{N}_K{K}"
        if (d / "ranker_alpha.npz").exists():
            cfg["ranker_a"] = MLPRanker.load(d / "ranker_alpha.npz")
            cfg["alpha_tuned"] = json.loads((d / "alpha.json").read_text(encoding="utf-8"))["alpha_tuned"]
        return cfg
    d = MODELS / f"N{N}_K{K}"
    g = json.loads((d / "gate.json").read_text(encoding="utf-8"))
    det, _ = LogisticDetector.load(d / "gate.npz")
    ranker, z = MLPRanker.load(d / "ranker.npz")
    return dict(design=float(g["design_ebn0_db"]), det=det, pa=float(g["platt_a"]), pb=float(g["platt_b"]),
                eta=float(g["eta"]), ranker=ranker, z=z, frozen_cfg=False, alpha_tuned=g.get("alpha_tuned"),
                ranker_a=MLPRanker.load(d / "ranker_alpha.npz") if (d / "ranker_alpha.npz").exists() else None)


def tune_alpha_frozen(N, K, cfg):
    """α tốt nhất theo độ phủ lỗi-đầu trung bình @1,2,4,8 trên khung lỗi KIỂM ĐỊNH đã qua cổng."""
    from src.utils.sc_error_dataset import load_split
    D = ROOT / "results" / "sc_error_dataset"
    snrs = {128: [2.0, 2.5, 3.0], 1024: [1.5, 2.0, 2.5]}[N]
    A, F, X = [], [], []
    for s in snrs:
        ds = load_split(D, N, K, s, "val"); m = ds.frame_error == 1
        A.append(ds.dec_llr_abs_info[m].astype(np.float32)); F.append(np.argmax(ds.error_vector[m], axis=1)); X.append(ds.features[m])
    A, F, X = np.concatenate(A), np.concatenate(F), np.concatenate(X)
    keep = _sigmoid(cfg["pa"] * cfg["det"].logits(X) + cfg["pb"]) > cfg["eta"]
    return pick_alpha(A[keep], F[keep])


def pick_alpha(A, F):
    tab = {}
    for al in ALPHA_GRID:
        o = dscf_order(A, al)[:, :T_MAX]
        hit = o == F[:, None]
        pos = np.where(hit.any(axis=1), np.argmax(hit, axis=1), 99)
        tab[al] = float(np.mean([(pos < T).mean() for T in (1, 2, 4, 8)]))
    best = max(tab, key=lambda a: (tab[a], -abs(a - 0.3)))
    return best, tab


def run_point(N, K, snr, n_frames, idx, cfg, alpha_t, save_frames, with_minllr=False):
    rate = K / N
    info, frozen, ga_m = construct_ga(N, K, cfg["design"], rate)
    ga_info = ga_m[info]
    dec = SCDecoder(N, frozen)
    det, pa, pb, eta, ranker, z = cfg["det"], cfg["pa"], cfg["pb"], cfg["eta"], cfg["ranker"], cfg["z"]
    mu2, sd2 = z["mu"], z["sd"]
    C2, ND2, AL2 = int(z["C"]), int(z["n_dscf"]), float(z["alpha"])
    sigma = ebn0_to_sigma(snr, rate)
    S = N * int(np.log2(N))
    ranker_a = cfg.get("ranker_a") if alpha_t is not None else None
    methods = (["minllr"] if with_minllr else []) + ["dscf", "nn2"] + (["dscf_a"] if alpha_t is not None else []) \
        + (["nn2_a"] if ranker_a is not None else [])
    R = float(ranker.macs_per_frame(C2))
    extra = {"minllr": 0.0, "dscf": float(K), "dscf_a": float(K), "nn2": K + R, "nn2_a": K + R}
    z8 = lambda: np.zeros(T_MAX, dtype=np.int64)
    st = {m: dict(err=z8(), rescue=z8(), rank=z8(), pm=z8(), harm=z8(), viol=z8()) for m in methods}
    full_pairs = [("dscf", "nn2")] + ([("dscf_a", "nn2")] if alpha_t is not None else []) \
        + ([("dscf_a", "nn2_a")] if ranker_a is not None else [])
    mats = {k: [np.zeros((T_MAX, T_MAX), dtype=np.int64) for _ in range(3)] for k in full_pairs}
    sameT = {k: [z8(), z8()] for k in (("dscf", "dscf_a"),) if alpha_t is not None}
    frames = sc_err = act_n = missed = multi = ml0 = act_wrong = 0
    pm_dev = 0.0; sel_dis = 0; sel_chk = 0
    batch = 3000 if N == 128 else 1000
    rng = np.random.default_rng([SEED, N, idx] if cfg["frozen_cfg"] else [SEED, N, K, idx])
    keep_sc, keep_act, keep_w = [], [], {m: [] for m in methods}
    t0 = time.perf_counter()
    while frames < n_frames:
        B = min(batch, n_frames - frames)
        bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
        x = encode(bits, info, N)
        llr, _ = awgn_llr(x, sigma, rng)
        u0, d0 = dec.decode(llr)
        e0 = u0[:, info] != bits
        wrong = np.any(e0, axis=1)
        a_dec = np.abs(d0[:, info])
        act = _sigmoid(pa * det.logits(det_features(a_dec, np.abs(llr))) + pb) > eta
        sc_err += int(wrong.sum()); act_n += int(act.sum()); missed += int((wrong & ~act).sum()); frames += B
        ia = np.where(act)[0]
        Wfull = {m: np.repeat(wrong[:, None], T_MAX, axis=1) for m in methods} if save_frames else None
        if ia.size:
            aD = a_dec[ia]; llr_a, bits_a, wrong_a = llr[ia], bits[ia], wrong[ia]
            llr64 = llr_a.astype(np.float64)
            pm0 = sequence_path_metric(u0[ia], d0[ia])
            m_true = channel_metric(bits_a, info, N, llr64)
            m0 = channel_metric(u0[ia][:, info], info, N, llr64)
            first_err = np.where(wrong_a, np.argmax(e0[ia], axis=1), -1)
            g1 = np.zeros(ia.size, dtype=bool)
            iw = np.where(wrong_a)[0]
            if iw.size:
                ug, _ = dec.decode(llr_a[iw], flip_pos=info[first_err[iw]])
                g1[iw] = ~np.any(ug[:, info] != bits_a[iw], axis=1)
            orig_better = wrong_a & g1 & (m0 < m_true - TOL)          # lượt gốc "có khả năng hơn" từ mã phát
            multi += int((wrong_a & ~g1).sum()); ml0 += int(orig_better.sum()); act_wrong += int(wrong_a.sum())
            orders = {"dscf": dscf_order(aD, AL2)[:, :T_MAX]}
            if with_minllr:
                orders["minllr"] = minllr_order(aD)[:, :T_MAX]
            if ranker_a is not None:
                ra, za = ranker_a
                candA, XA = build_candidates_and_features_v2(aD, ga_info, int(za["C"]), int(za["n_dscf"]), float(za["alpha"]))
                oA = np.argsort(-ra.logits((XA - za["mu"]) / za["sd"]), axis=1, kind="stable")
                orders["nn2_a"] = np.take_along_axis(candA, oA, axis=1)[:, :T_MAX]
            if alpha_t is not None:
                orders["dscf_a"] = dscf_order(aD, alpha_t)[:, :T_MAX]
            cand2, X2 = build_candidates_and_features_v2(aD, ga_info, C2, ND2, AL2)
            o2 = np.argsort(-ranker.logits((X2 - mu2) / sd2), axis=1, kind="stable")
            orders["nn2"] = np.take_along_axis(cand2, o2, axis=1)[:, :T_MAX]
            W = {}
            for m in methods:
                seq = orders[m]
                pms, mcs, outs = [pm0], [m0], [u0[ia][:, info]]
                for t in range(T_MAX):
                    ut, dt = dec.decode(llr_a, flip_pos=info[seq[:, t]])
                    pms.append(sequence_path_metric(ut, dt)); mcs.append(channel_metric(ut[:, info], info, N, llr64)); outs.append(ut[:, info])
                PM = np.stack(pms, axis=1); MC = np.stack(mcs, axis=1)
                pm_dev = max(pm_dev, float(np.abs((PM - PM[:, :1]) - (MC - MC[:, :1])).max()))
                sel_dis += int((np.argmin(PM, axis=1) != np.argmin(MC, axis=1)).sum()); sel_chk += ia.size
                hit = seq == first_err[:, None]
                pos = np.where(hit.any(axis=1), np.argmax(hit, axis=1), 10 ** 6)
                Wm = np.zeros((ia.size, T_MAX), dtype=bool)
                for T in range(1, T_MAX + 1):
                    sel = np.argmin(PM[:, :1 + T], axis=1)
                    out = outs[0].copy()
                    for j in range(1, 1 + T):
                        pick = sel == j
                        if pick.any():
                            out[pick] = outs[j][pick]
                    nw = np.any(out != bits_a, axis=1); Wm[:, T - 1] = nw
                    in_list = pos < T
                    ok1 = wrong_a & g1 & ~orig_better                 # cứu được và từ mã phát thắng lượt gốc
                    rank = ok1 & ~in_list
                    pmc = ok1 & in_list & nw                          # thua một ứng viên lật khác
                    harm = ~wrong_a & nw
                    assert not np.any(orig_better & ~nw), "lượt gốc thắng từ mã phát mà khung vẫn được cứu?"
                    assert not np.any(wrong_a & ~g1 & ~nw) and not np.any(rank & ~nw)
                    assert not np.any(pmc & (sel == 0)), "ứng viên đúng thua lượt gốc dù m_true < m0?"
                    m_sel = np.take_along_axis(MC, sel[:, None], axis=1)[:, 0]
                    s = st[m]; i = T - 1
                    s["err"][i] += int(nw.sum()); s["rescue"][i] += int((wrong_a & ~nw).sum())
                    s["rank"][i] += int(rank.sum()); s["pm"][i] += int(pmc.sum()); s["harm"][i] += int(harm.sum())
                    s["viol"][i] += int(((harm | pmc) & ~(m_sel < m_true - TOL)).sum())
                W[m] = Wm
                if save_frames:
                    Wfull[m][ia] = Wm
            for (ma, mb), M in mats.items():
                Wd, Wn = W[ma].astype(np.int64), W[mb].astype(np.int64)
                M[0] += (1 - Wd).T @ Wn; M[1] += Wd.T @ (1 - Wn); M[2] += Wd.T @ Wn
            for (a, b), acc in sameT.items():
                acc[0] += (~W[a] & W[b]).sum(axis=0); acc[1] += (W[a] & ~W[b]).sum(axis=0)
        if save_frames:
            keep_sc.append(wrong); keep_act.append(act)
            for m in methods:
                keep_w[m].append(Wfull[m])
        if (frames // batch) % 25 == 0 or frames >= n_frames:
            print(f"  {frames:>7}/{n_frames} [{time.perf_counter() - t0:6.1f}s] SC {sc_err / frames:.4f} act {act_n / frames:.3f} "
                  + " ".join(f"{m}@4 {(st[m]['err'][3] + missed) / frames:.5f}" for m in methods), flush=True)
    el = time.perf_counter() - t0
    a = act_n / frames
    rows, prow = [], []
    for m in methods:
        s = st[m]
        for T in range(1, T_MAX + 1):
            i = T - 1
            fe = int(s["err"][i]) + missed
            assert fe == missed + multi + ml0 + int(s["rank"][i] + s["pm"][i] + s["harm"][i]), (m, T)
            lo, hi = cp_ci(fe, frames)
            rows.append(dict(N=N, K=K, snr=snr, method=m, T=T, frames=frames, frame_errors_sc=sc_err, fer_sc=sc_err / frames,
                             activation_rate=a, fe_end=fe, fer_end=fe / frames, fer_end_lo=lo, fer_end_hi=hi,
                             err_miss=missed, err_multi=multi, err_ml0=ml0, err_rank=int(s["rank"][i]), err_pm=int(s["pm"][i]),
                             err_harm=int(s["harm"][i]), floor=missed + multi + ml0, rescued=int(s["rescue"][i]),
                             ml_type_violations=int(s["viol"][i]),
                             cost_multiplier=(S * (1 + a * T) + 12 + a * extra[m]) / S,
                             alpha=(alpha_t if m in ("dscf_a", "nn2_a") else AL2 if m in ("dscf", "nn2") else ""), elapsed_s_point=round(el, 1)))
    inactive_wrong = missed; inactive_correct = frames - act_n - missed
    for (ma, mb), M in mats.items():
        for Td in range(1, T_MAX + 1):
            for Tn in range(1, T_MAX + 1):
                b, c, d11 = int(M[0][Td - 1, Tn - 1]), int(M[1][Td - 1, Tn - 1]), int(M[2][Td - 1, Tn - 1])
                pc = PairedBinaryCounts(act_n - b - c - d11 + inactive_correct, b, c, d11 + inactive_wrong)
                fe_d = int(st[ma]["err"][Td - 1]) + missed; fe_n = int(st[mb]["err"][Tn - 1]) + missed
                assert pc.n == frames and pc.n10 + pc.n11 == fe_d and pc.n01 + pc.n11 == fe_n
                prow.append(dict(N=N, K=K, snr=snr, pair=f"{ma}|{mb}", T_a=Td, T_b=Tn, frames=frames, fe_a=fe_d, fe_b=fe_n, n01=b, n10=c,
                                 mcnemar_exact_p=mcnemar_exact(pc)))
    for (m1, m2), acc in sameT.items():
        for T in range(1, T_MAX + 1):
            b, c = int(acc[0][T - 1]), int(acc[1][T - 1])
            fa = int(st[m1]["err"][T - 1]) + missed; fb = int(st[m2]["err"][T - 1]) + missed
            pc = PairedBinaryCounts(frames - b - c - (fb - b), b, c, fb - b)
            prow.append(dict(N=N, K=K, snr=snr, pair=f"{m1}|{m2}", T_a=T, T_b=T, frames=frames, fe_a=fa, fe_b=fb, n01=b, n10=c,
                             mcnemar_exact_p=mcnemar_exact(pc)))
    meta = dict(snr=snr, idx=idx, frames=frames, activation_rate=a, frame_errors_sc=sc_err, design_ebn0_db=cfg["design"],
                gate=dict(platt_a=pa, platt_b=pb, eta=eta), alpha_tuned=alpha_t, floor=missed + multi + ml0,
                err_miss=missed, err_multi=multi, err_ml0=ml0, activated_sc_wrong=act_wrong,
                pm_identity=dict(max_abs_dev=pm_dev, argmin_disagreements=sel_dis, checked=sel_chk),
                ml_type_violations=int(sum(int(st[m]["viol"].sum()) for m in methods)), elapsed_s=round(el, 1))
    fr = None
    if save_frames:
        fr = dict(sc_wrong=np.packbits(np.concatenate(keep_sc)), act=np.packbits(np.concatenate(keep_act)), frames=np.int64(frames))
        for m in methods:
            fr[f"wrong_{m}"] = np.packbits(np.concatenate(keep_w[m]), axis=0)      # (ceil(frames/8), 8 cột T)
    return rows, prow, meta, fr


def merge_write(path, new_rows, snr):
    old = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            old = [r for r in csv.DictReader(fh) if abs(float(r["snr"]) - snr) > 1e-9]
    allr = sorted(old + [{k: str(v) for k, v in r.items()} for r in new_rows], key=lambda r: float(r["snr"]))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(new_rows[0].keys())); w.writeheader(); w.writerows(allr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True); ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--snr", type=float, required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--frames", type=int, default=None); ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--save-frames", action="store_true", dest="save_frames")
    ap.add_argument("--no-alpha", action="store_true", dest="no_alpha")
    ap.add_argument("--with-minllr", action="store_true", dest="with_minllr")
    ap.add_argument("--alpha", type=float, default=None,
                    help="ép α của dscf_a (phân tích α theo SNR); khi đó KHÔNG chạy nn2_a và meta ghi alpha_override")
    args = ap.parse_args()
    N, K = args.N, args.K
    cfg = load_config(N, K)
    if cfg["frozen_cfg"]:
        grid = FROZEN[(N, K)]
        idx = next(i for i, (s, _) in enumerate(grid) if abs(s - args.snr) < 1e-9)
        n_frames = min(grid[idx][1], args.frames) if args.frames else grid[idx][1]
        alpha_t, alpha_tab = (None, None) if args.no_alpha else tune_alpha_frozen(N, K, cfg)
        assert args.no_alpha or cfg["alpha_tuned"] in (None, alpha_t)
    else:
        assert args.frames and args.idx is not None, "cấu hình bổ sung cần --frames và --idx"
        idx, n_frames = args.idx, args.frames
        alpha_t, alpha_tab = (None, None) if args.no_alpha else (cfg["alpha_tuned"], None)
    if args.alpha is not None:                     # α ép bằng tay: bỏ bộ xếp hạng huấn luyện với α đã chỉnh
        alpha_t, alpha_tab = float(args.alpha), None
        cfg["ranker_a"] = None
    OUT.mkdir(parents=True, exist_ok=True)
    rows, prow, meta, fr = run_point(N, K, args.snr, n_frames, idx, cfg, alpha_t, args.save_frames, args.with_minllr)
    stem = OUT / f"N{N}_K{K}_{args.tag}"
    merge_write(pathlib.Path(str(stem) + ".csv"), rows, args.snr)
    merge_write(pathlib.Path(str(stem) + "_pairs.csv"), prow, args.snr)
    mp = pathlib.Path(str(stem) + ".meta.json")
    allm = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else dict(
        purpose="T = 1…8 with six-class error budget, alpha-tuned DSCF and per-frame outcomes (EXP-021)",
        N=N, K=K, seed=SEED, schema_version="regime-study-1",
        env=dict(python=platform.python_version(), numpy=np.__version__), points={})
    if alpha_tab is not None:
        allm["alpha_validation_table"] = {str(k): v for k, v in alpha_tab.items()}
    if args.alpha is not None:
        meta["alpha_override"] = True
    allm["points"][f"{args.snr:g}"] = meta
    mp.write_text(json.dumps(allm, indent=1, ensure_ascii=False), encoding="utf-8")
    if fr is not None:
        np.savez_compressed(str(OUT / f"N{N}_K{K}_snr{args.snr:g}_{args.tag}_frames".replace(".", "p")) + ".npz", **fr)
    print(f"# saved {stem.name}.* ({meta['elapsed_s']} s) alpha_t={alpha_t} pm_dev={meta['pm_identity']['max_abs_dev']:.2e} "
          f"viol={meta['ml_type_violations']} floor={meta['floor']}")
    for r in rows:
        if r["T"] in (1, 4, 8):
            print(f"  {r['method']:>6} T={r['T']} FER {r['fer_end']:.5f} C {r['cost_multiplier']:.3f} | miss {r['err_miss']} multi {r['err_multi']} "
                  f"ml0 {r['err_ml0']} | rank {r['err_rank']} pm {r['err_pm']} harm {r['err_harm']}")


if __name__ == "__main__":
    main()

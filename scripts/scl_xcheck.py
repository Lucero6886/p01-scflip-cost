"""EXP-024 P6 (01/12/2026): đối chiếu bộ giải mã SC-list của polarlib với một hiện thực ĐỘC LẬP.

Thư viện ngoài: python-polar-coding 0.0.1 (Grigory Timofeev, giấy phép MIT, https://github.com/fr0mhell/python-polar-coding),
lớp `SCListDecoder`: mỗi đường là một đối tượng SC riêng, tách đường bằng sao chép, sắp xếp bằng `sorted` của Python,
số thực float64. Nhân của nó là MIN-SUM và path metric XẤP XỈ (cộng |LLR| khi quyết định trái dấu LLR) — đúng chế độ
`mode="minsum"` của polarlib.scl. Hai hiện thực không dùng chung dòng mã nào.

(a) NGOÀI so với polarlib (min-sum): cùng tập đóng băng (GA 2,0 dB), cùng LLR kênh của luồng thử [91001, 1024, idx];
    so N quyết định của đường có path metric tốt nhất. Kiểm trước với L = 1 (so với SCDecoder(mode="minsum")).
    Khác biệt duy nhất được phép: polarlib tính float32, thư viện ngoài float64 → khung lệch (nếu có) phải có hai ứng viên
    cách nhau dưới sai số làm tròn; script in khoảng cách PM của từng khung lệch.
(b) CHẾ ĐỘ CHÍNH XÁC (dùng trong bài): với mỗi đường còn sống, PM phải bằng hằng số của khung trừ nửa tương quan giữa LLR
    kênh và từ mã của đường đó: PM_l − PM_0 = MC_l − MC_0 (MC tính ở float64). Kiểm trên mọi đường, L = 2 và 4; đồng thời
    kiểm đường có PM nhỏ nhất cũng là đường có MC nhỏ nhất.
(c) chạy lại `scl_fast.py --selftest` (bản sao chép lười trùng bản gốc; SCL với L = 1 trùng SC) và ghi kết quả.

Cái KHÔNG được kiểm bằng thư viện ngoài: nhân boxplus chính xác trong SCL (thư viện ngoài chỉ có min-sum) — phần đó dựa
vào (b), (c) và phép đối chiếu lượt SC chính xác của EXP-020.

    pip install --target <ext> --no-deps python-polar-coding==0.0.1 numba llvmlite anytree
    python3 -I scripts/scl_xcheck.py external --ext <ext> --snr 2.0 --L 2 --frames 1500 --tag 20261201
    python3 -I scripts/scl_xcheck.py identity --tag 20261201
    python3 -I scripts/scl_xcheck.py merge --tag 20261201
Kết quả (tệp MỚI): results/external_xcheck/scl_vs_pypolarcoding_*_<tag>.json, scl_pm_identity_<tag>.json, scl_xcheck_<tag>.json
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys, time, pathlib, platform
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder
from polarlib.scl import SCLDecoder

N, K, DESIGN, SEED = 1024, 512, 2.0, 91001
GRID = {1.5: 0, 2.0: 1, 2.5: 2, 3.0: 3}
OUT = ROOT / "results" / "external_xcheck"
PROTOCOL = ROOT / "results" / "review_checks" / "PROTOCOL_EXP024_20261201.md"


def stag(s):
    return f"{s:g}".replace(".", "p")


def frames_of(snr, n):
    info, frozen, _ = construct_ga(N, K, DESIGN, K / N); rng = np.random.default_rng([SEED, N, GRID[snr]])
    out_b, out_l = [], []; done = 0
    while done < n:                                   # đúng thứ tự rút số của mọi script (lô 1000: bit rồi nhiễu)
        bits = rng.integers(0, 2, (1000, K), dtype=np.uint8); llr, _ = awgn_llr(encode(bits, info, N), ebn0_to_sigma(snr, K / N), rng)
        out_b.append(bits); out_l.append(llr); done += 1000
    return info, frozen, np.concatenate(out_b)[:n], np.concatenate(out_l)[:n]


def external(ext, snr, L, n, tag):
    sys.path.insert(0, str(ext))
    import numba                                      # thư viện ngoài cần numba
    from python_polar_coding.polar_codes.sc_list.decoder import SCListDecoder
    from python_polar_coding.polar_codes.sc.decoder import SCDecoder as ExtSC
    info, frozen, bits, llr = frames_of(snr, n); mask = (~frozen).astype(np.int64); t0 = time.perf_counter()
    # (0) cùng phép biến đổi và cùng thứ tự chỉ số: từ mã không nhiễu phải giải ra đúng
    x = encode(bits[:5], info, N); clean = (1.0 - 2.0 * x.astype(np.float64)) * 10.0; e = ExtSC(n=10, mask=mask, is_systematic=False)
    assert all(np.array_equal(np.asarray(e.decode_internal(clean[i]))[info], bits[i]) for i in range(5)), "thứ tự chỉ số / phép biến đổi khác nhau"
    # (1) L = 1 của thư viện ngoài so với SC min-sum của polarlib (100 khung)
    u_sc, _ = SCDecoder(N, frozen, mode="minsum").decode(llr[:100]); d1 = SCListDecoder(n=10, mask=mask, is_systematic=False, L=1); mis1 = 0
    for i in range(100):
        mis1 += int(np.any(np.asarray(d1.decode_internal(llr[i].astype(np.float64))).astype(np.uint8) != u_sc[i]))
    # (2) SCL-L
    ours = SCLDecoder(N, frozen, L, mode="minsum"); U, PM, _ = ours.decode(llr); sel = np.argmin(PM, axis=1); u_our = U[np.arange(n), sel]
    srt = np.sort(PM, axis=1); gap_final = srt[:, 1] - srt[:, 0]
    mism, bit_mis, per = [], 0, []
    for i in range(n):
        d = SCListDecoder(n=10, mask=mask, is_systematic=False, L=L)        # đối tượng mới cho mỗi khung (thư viện giữ trạng thái đường)
        u_ext = np.asarray(d.decode_internal(llr[i].astype(np.float64))).astype(np.uint8)
        nb = int((u_ext != u_our[i]).sum())
        if nb:
            pm_ext = sorted(-float(p._path_metric) for p in d.paths)
            mism.append(dict(frame=i, bits_different=nb, our_final_pm_gap=float(gap_final[i]), our_pm=[float(v) for v in srt[i]], ext_pm=pm_ext,
                             ext_best_equals_another_of_our_paths=bool(any(np.array_equal(u_ext, U[i, l]) for l in range(L)))))
            bit_mis += nb
        if (i + 1) % 100 == 0:
            print(f"  {snr} dB L={L}: {i + 1}/{n} khung [{time.perf_counter() - t0:.0f}s] khung lệch {len(mism)}", flush=True)
    fe_our = int(np.any(u_our[:, info] != bits, axis=1).sum())
    res = dict(purpose="SCL of polarlib (min-sum mode) vs an independent implementation on identical channel LLRs (EXP-024 P6a)",
               external=dict(name="python-polar-coding", version="0.0.1", licence="MIT", url="https://github.com/fr0mhell/python-polar-coding",
                             decoder="python_polar_coding.polar_codes.sc_list.decoder.SCListDecoder", kernels="min-sum f, approximate path metric, float64"),
               ours=dict(decoder="polarlib.scl.SCLDecoder(mode='minsum')", arithmetic="float32"),
               code=dict(N=N, K=K, construction="GA, design Eb/N0 = 2.0 dB", crc="none"), snr=snr, L=L, frames=n,
               stream=f"default_rng([{SEED}, {N}, {GRID[snr]}]), first {n} frames", index_map="identity (both natural order; checked on noise-free codewords)",
               L1_vs_sc_minsum=dict(frames=100, frames_with_any_mismatch=mis1), decision_bits_compared=n * N, decision_bit_mismatches=bit_mis,
               frames_with_any_mismatch=len(mism), mismatching_frames=mism, frame_errors_ours=fe_our, smallest_final_pm_gap=float(gap_final.min()),
               protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), env=dict(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__),
               elapsed_s=round(time.perf_counter() - t0, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"scl_vs_pypolarcoding_L{L}_snr{stag(snr)}_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"# {snr} dB L={L}: {n} khung, {n * N} bit; khung lệch {len(mism)} (bit lệch {bit_mis}); L=1 so với SC min-sum: {mis1}/100 khung lệch; {res['elapsed_s']} s")


def channel_metric_x(x, llr64):
    return -0.5 * np.sum(llr64[:, None, :] * (1.0 - 2.0 * x.astype(np.float64)), axis=2)


def identity(tag):
    from scl_fast import SCLDecoderLazy
    res = dict(purpose="exact-kernel SCL of polarlib: path metric of every surviving path against the channel-correlation identity (EXP-024 P6b)",
               identity="PM_l - PM_0 = MC_l - MC_0, MC = -1/2 * sum_j L_j * s_j(codeword of path l), computed in float64", points={},
               protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
    for snr, L, n in ((2.0, 2, 20000), (1.5, 2, 10000), (3.0, 2, 20000), (2.0, 4, 5000), (1.5, 4, 5000)):
        info, frozen, bits, llr = frames_of(snr, n); dec = SCLDecoderLazy(N, frozen, L); t0 = time.perf_counter(); dev = 0.0; dis = 0; paths = 0; fe = 0; mingap = np.inf
        for c in range(0, n, 1000):
            U, PM, X = dec.decode(llr[c:c + 1000]); MC = channel_metric_x(X, llr[c:c + 1000].astype(np.float64)); PM = PM.astype(np.float64)
            dev = max(dev, float(np.abs((PM - PM[:, :1]) - (MC - MC[:, :1])).max())); dis += int((np.argmin(PM, axis=1) != np.argmin(MC, axis=1)).sum()); paths += PM.size
            sel = np.argmin(PM, axis=1); fe += int(np.any(U[np.arange(U.shape[0]), sel][:, info] != bits[c:c + 1000], axis=1).sum())
            s = np.sort(PM, axis=1); mingap = min(mingap, float((s[:, 1] - s[:, 0]).min()))
            assert np.array_equal(X, encode(U[:, :, info].reshape(-1, K), info, N).reshape(X.shape)), "x_hat không phải từ mã của U"
        res["points"][f"{snr:g}_L{L}"] = dict(snr=snr, L=L, frames=n, paths_checked=paths, max_abs_dev=dev, argmin_disagreements=dis, frame_errors=fe, smallest_pm_gap=mingap,
                                              elapsed_s=round(time.perf_counter() - t0, 1))
        print(f"  {snr} dB L={L}: {n} khung, {paths} đường; lệch lớn nhất {dev:.2e}; argmin khác nhau {dis}; khung lỗi {fe}; khoảng PM nhỏ nhất {mingap:.2e}", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "scl_fast.py"), "--selftest"], capture_output=True, text=True)
    res["scl_fast_selftest"] = dict(returncode=r.returncode, last_line=r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "", lines=r.stdout.strip().splitlines())
    assert r.returncode == 0 and res["scl_fast_selftest"]["last_line"] == "SELFTEST OK"
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"scl_pm_identity_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"# saved scl_pm_identity_{tag}.json; selftest: {res['scl_fast_selftest']['last_line']}")


def merge(tag):
    ext = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob(f"scl_vs_pypolarcoding_L*_snr*_{tag}.json"))]
    idt = json.loads((OUT / f"scl_pm_identity_{tag}.json").read_text(encoding="utf-8"))
    tot = dict(frames=sum(e["frames"] for e in ext), bits=sum(e["decision_bits_compared"] for e in ext), frames_with_any_mismatch=sum(e["frames_with_any_mismatch"] for e in ext),
               bit_mismatches=sum(e["decision_bit_mismatches"] for e in ext), runs=[dict(snr=e["snr"], L=e["L"], frames=e["frames"], mismatching=e["frames_with_any_mismatch"]) for e in ext])
    ip = idt["points"]
    out = dict(purpose="EXP-024 P6 summary: SCL cross-check", external_minsum=tot,
               exact_identity=dict(paths=sum(v["paths_checked"] for v in ip.values()), frames=sum(v["frames"] for v in ip.values()), max_abs_dev=max(v["max_abs_dev"] for v in ip.values()),
                                   argmin_disagreements=sum(v["argmin_disagreements"] for v in ip.values())),
               selftest=idt["scl_fast_selftest"]["last_line"], not_checked_externally="exact-boxplus kernel inside SCL (the external library implements min-sum only)")
    (OUT / f"scl_xcheck_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("external"); a.add_argument("--ext", required=True); a.add_argument("--snr", type=float, required=True); a.add_argument("--L", type=int, default=2)
    a.add_argument("--frames", type=int, default=1000); a.add_argument("--tag", required=True)
    a = sub.add_parser("identity"); a.add_argument("--tag", required=True)
    a = sub.add_parser("merge"); a.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.cmd == "external":
        external(pathlib.Path(args.ext), args.snr, args.L, args.frames, args.tag)
    elif args.cmd == "identity":
        identity(args.tag)
    else:
        merge(args.tag)


if __name__ == "__main__":
    main()

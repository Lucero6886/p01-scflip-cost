"""Đối chiếu lượt SC của polarlib với một hiện thực ĐỘC LẬP (EXP-020, 27/11/2026).

Thư viện ngoài: py-polar-codes 1.2.2 (Brendon McBain, giấy phép MIT,
https://github.com/mcba1n/polar-codes) — bộ giải mã SC kiểu "permuted SC"
(Vangala–Viterbo–Hong 2014), viết bằng vòng lặp Python thuần, miền log chính xác.
Hai hiện thực KHÔNG dùng chung dòng mã nào: polarlib đệ quy theo cây và vector
hoá theo lô; thư viện ngoài duyệt bảng L/B theo tầng.

Cái được kiểm: với CÙNG tập đóng băng (GA, thiết kế 2,0 dB), CÙNG LLR kênh của
stream 91001, hai bộ giải mã phải cho cùng N quyết định bit và cùng N LLR quyết
định (sai khác chỉ do float32 so với float64).

Cái KHÔNG được kiểm: phép xây tập đóng băng, kênh, bộ mã hoá, các lượt giải mã
lại có ép bit, path metric, SCL — chúng không đi qua thư viện ngoài.

Quy ước chỉ số: polarlib dùng x = u·F^{⊗n} thứ tự tự nhiên; thư viện ngoài dùng
đồ thị đảo bit. Vì hoán vị đảo bit π giao hoán với F^{⊗n}, vị trí j của thư viện
ứng với vị trí π(j) của polarlib (áp cho LLR kênh, tập đóng băng và kết quả).

Cách dùng (thư viện ngoài cài vào một thư mục riêng, không cài vào hệ thống):
    pip install --target <thư_mục> --no-deps py-polar-codes==1.2.2
    python3 scripts/xcheck_sc_external.py --ext <thư_mục> --snr 2.0 --frames 600 --tag 20261127
Kết quả (tệp MỚI): results/external_xcheck/sc_vs_pypolarcodes_<tag>.json
"""
from __future__ import annotations

import argparse, json, sys, time, types, pathlib, platform

if hasattr(sys.stdout, "reconfigure"):          # in tiếng Việt được trên console Windows
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr, SCDecoder

SEED = 91001
GRID_IDX = {1.5: 0, 2.0: 1, 2.5: 2, 3.0: 3}     # như GRIDS[1024] của sweep_selective_snr.py


def load_external(ext_dir):
    """Nạp riêng mô-đun SCD của thư viện ngoài (bỏ qua __init__ vì nó kéo theo giao diện đồ hoạ)."""
    pkg_dir = pathlib.Path(ext_dir) / "polarcodes"
    pkg = types.ModuleType("polarcodes")
    pkg.__path__ = [str(pkg_dir)]
    sys.modules["polarcodes"] = pkg
    sys.path.append(str(ext_dir))
    from polarcodes.SCD import SCD
    return SCD


class _PC:
    """Vỏ tối thiểu mà lớp SCD của thư viện ngoài cần."""
    def __init__(self, N, n, frozen_idx):
        self.N, self.n = N, n
        self.frozen = frozen_idx
        self.likelihoods = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True, help="thư mục đã cài py-polar-codes (--target)")
    ap.add_argument("--snr", type=float, action="append", required=True)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    SCD = load_external(args.ext)
    N, K, n = 1024, 512, 10
    info, frozen, _ = construct_ga(N, K, 2.0, 0.5)
    dec = SCDecoder(N, frozen)
    rev = np.array([int(format(i, f"0{n}b")[::-1], 2) for i in range(N)])
    frozen_ext = set(int(j) for j in np.where(frozen[rev])[0])
    out_dir = ROOT / "results" / "external_xcheck"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"sc_vs_pypolarcodes_{args.tag}.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(
        purpose="SC pass of polarlib vs independent implementation on identical LLRs (EXP-020)",
        external=dict(name="py-polar-codes", version="1.2.2", licence="MIT",
                      url="https://github.com/mcba1n/polar-codes", decoder="polarcodes.SCD.SCD"),
        code=dict(N=N, K=K, construction="GA, design Eb/N0 = 2.0 dB", crc="none"),
        index_map="external position j ↔ polarlib position bitrev(j)",
        not_checked=["construction", "channel", "encoder", "forced-bit re-decodes",
                     "path metric", "SCL"],
        env=dict(python=platform.python_version(), numpy=np.__version__),
        points={})
    for snr in args.snr:
        rng = np.random.default_rng([SEED, N, GRID_IDX[snr]])
        bits = rng.integers(0, 2, (1000, K), dtype=np.uint8)      # đúng lô đầu của stream
        x = encode(bits, info, N)
        llr, _ = awgn_llr(x, ebn0_to_sigma(snr, 0.5), rng)
        F = min(args.frames, 1000)
        u0, d0 = dec.decode(llr[:F])
        sc_wrong = np.any(u0[:, info] != bits[:F], axis=1)
        t0 = time.perf_counter()
        bit_mismatch = frame_mismatch = 0
        max_abs = max_rel = 0.0
        for f in range(F):
            pc = _PC(N, n, frozen_ext)
            pc.likelihoods = llr[f].astype(np.float64)[rev]
            ext = SCD(pc)
            u_ext = np.asarray(ext.decode())[rev]                # về thứ tự của polarlib
            lam_ext = ext.L[:, n][rev]
            nb = int(np.count_nonzero(u_ext != u0[f]))
            bit_mismatch += nb
            frame_mismatch += int(nb > 0)
            dabs = np.abs(lam_ext - d0[f].astype(np.float64))
            max_abs = max(max_abs, float(dabs.max()))
            max_rel = max(max_rel, float((dabs / np.maximum(np.abs(lam_ext), 1.0)).max()))
        el = time.perf_counter() - t0
        res["points"][f"{snr:g}"] = dict(
            frames=F, stream=f"default_rng([{SEED}, {N}, {GRID_IDX[snr]}]), first batch",
            sc_frame_errors=int(sc_wrong.sum()),
            decision_bits_compared=F * N, decision_bit_mismatches=bit_mismatch,
            frames_with_any_mismatch=frame_mismatch,
            max_abs_decision_llr_diff=max_abs, max_rel_decision_llr_diff=max_rel,
            elapsed_s=round(el, 1))
        print(f"{snr} dB: {F} frames ({int(sc_wrong.sum())} SC errors) — "
              f"bit mismatches {bit_mismatch}/{F * N}, frames differing {frame_mismatch}, "
              f"max |Δλ| {max_abs:.3e} (rel {max_rel:.3e})  [{el:.0f} s]", flush=True)
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"# saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

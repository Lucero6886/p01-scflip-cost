"""Bộ đếm phép toán PHẠM VI ĐẦY ĐỦ C_f — bản 2 (DERIVED, EXP-021, 28/11/2026).

Thay cho ``cost_extended_scope.py`` (27/11) ở ba chỗ mà phản biện 28/11 chỉ ra:

1. MỘT quy ước duy nhất cho mọi bộ giải mã: mỗi phép so sánh là một phép. Bộ chọn L đường trong 2L
   của SCL được đếm bằng số phép so sánh (bản 27/11, cột "lean", chép cột ``sort_ops`` của CSV đóng
   băng = MỘT phép cho mỗi bit thông tin — trong khi bộ sắp xếp của bộ giải mã có cổng lại được đếm
   theo số phép so sánh).
2. Path metric: mặc định đếm TRỰC TUYẾN — mọi lượt SC (kể cả lượt đầu của khung không kích hoạt)
   đều cập nhật PM ở cả N bit: PM = (1 + aT)·N. Cột ``PM_posthoc`` giữ phương án bản 27/11
   (chỉ tính PM cho khung kích hoạt, a(1 + T)·N, cần đệm N LLR quyết định).
3. Mỗi thành phần có CÔNG THỨC (theo N, K, T, L) ghi trong tệp meta — không chỉ con số.

Đơn vị: S = N·log2 N phép nút của một lượt SC. Mọi phép số học sơ cấp — phép nút f/g, nhân–cộng dồn,
tra bảng, cộng, so sánh — có trọng số 1. KHÔNG đếm: truy cập bộ nhớ, điều khiển, phép bit (tổng riêng
phần), sao chép đường của SCL. Đây KHÔNG phải diện tích, năng lượng hay độ trễ.

Hai hàm đếm so sánh (dùng cho MỌI bộ giải mã):
    sort(n)      = n·⌈log2 n⌉ − 2^⌈log2 n⌉ + 1              sắp trộn, xấu nhất
    select(n, m) = (n − 1) + (m − 1)·⌈log2 n⌉               cây đấu loại: m phần tử nhỏ nhất theo thứ tự
    topm(n, m)   = min(sort(n), select(n, m))

Thành phần (xem ``components`` trong meta):
  mọi khung      : lượt SC (S) · PM lượt đầu (N) · 12 thống kê của cổng + tích vô hướng
  mỗi kích hoạt  : metric DSCF (K tra bảng + 2K − 1 cộng) · chọn T vị trí · [bộ xếp hạng: sắp K giá trị
                   M_α (đặc trưng thứ 10 là hạng DSCF toàn cục), ghép hồ 32, 99 phép đặc trưng,
                   8448 MAC, 768 phép kích hoạt, chọn T trong 32] · T lượt SC · T·N cập nhật PM · T so sánh PM
  SCL-L          : phép nút (từ CSV đóng băng) · PM: L(N − K) + 2LK · chọn: K·select(2L, L)

Đầu vào : results/regime_study/N<N>_K<K>_<tag>.csv (tỷ lệ kích hoạt a, FER);
          results/scl_baseline/scl_N<N>_K<K>_L{2,4}.csv (chỉ để lấy số phép nút f/g; nếu không có: L·S)
Đầu ra  : results/regime_study/cost_full_scope_derived_N<N>_K<K>_<tag>.csv (+ .meta.json)

    python3 scripts/cost_full_scope.py --N 1024 --K 512 --tag 20261128
"""
from __future__ import annotations

import argparse, csv, json, math, pathlib, sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "regime_study"
C_POOL, N_DSCF, HID, D_IN, G_FEAT = 32, 8, 24, 10, 12


def clog(n):
    return math.ceil(math.log2(n))


def sort_cmp(n):
    return n * clog(n) - 2 ** clog(n) + 1


def select_cmp(n, m):
    return (n - 1) + (m - 1) * clog(n)


def topm(n, m):
    return min(sort_cmp(n), select_cmp(n, m))


def gate_always_on(N, K):
    """12 thống kê + tích vô hướng, chạy ở MỌI khung. Trả về [(tên, loại, số phép, công thức)]."""
    q = K // 2 + 1                                   # phân vị 50 % nội suy cần K/2 + 1 giá trị nhỏ nhất
    return [
        ("gate: min of K leaf magnitudes", "cmp", K - 1, "K - 1"),
        ("gate: sum of K leaf magnitudes (mean)", "add", K - 1, "K - 1"),
        ("gate: sum of squares (std): K squares, mean^2, sqrt", "mul", K + 2, "K + 2"),
        ("gate: sum of squares (std): accumulate", "add", K - 1, "K - 1"),
        ("gate: three threshold counts", "cmp", 3 * K, "3K"),
        ("gate: order statistics for the 5/10/25/50 % quantiles", "cmp", topm(K, q), "topm(K, K/2 + 1)"),
        ("gate: four quantile interpolations", "mul", 4, "4"),
        ("gate: min of N channel magnitudes", "cmp", N - 1, "N - 1"),
        ("gate: sum of N channel magnitudes (mean)", "add", N - 1, "N - 1"),
        ("gate: 12-input dot product (standardisation, Platt and threshold folded)", "mac", G_FEAT, "12"),
    ]


def per_activation(method, N, K, T):
    """Mỗi khung kích hoạt, KHÔNG kể T lượt SC và cập nhật PM (tính riêng)."""
    items = []
    if method in ("dscf", "dscf_a", "nn2", "nn2_a"):
        items += [("metric: K softplus look-ups", "lut", K, "K"),
                  ("metric: prefix sums and K additions", "add", 2 * K - 1, "2K - 1")]
    if method == "minllr":
        items += [("select T smallest leaf magnitudes (shared with the gate order statistics)", "cmp", 0, "0")]
    if method in ("dscf", "dscf_a"):
        items += [("select T smallest metric values", "cmp", topm(K, T), "topm(K, T)")]
    if method in ("nn2", "nn2_a"):
        R = C_POOL * (D_IN * HID + HID)
        items += [("ranker: full sort of K metric values (global DSCF rank feature, top-8)", "cmp", sort_cmp(K), "sort(K)"),
                  ("ranker: pool merge, de-duplication and back-fill", "cmp", N_DSCF + N_DSCF * clog(C_POOL), "8 + 8*5"),
                  ("ranker: candidate features (66 look-ups, 33 multiplications)", "lut", 3 * C_POOL + 3, "3*32 + 3"),
                  ("ranker: multiply-accumulates 32*(10*24 + 24)", "mac", R, "32*(10*24 + 24)"),
                  ("ranker: hidden activations 32*24", "cmp", C_POOL * HID, "32*24"),
                  ("ranker: select T best of 32 scores", "cmp", topm(C_POOL, T), "topm(32, T)")]
    items += [("output: T path-metric comparisons", "cmp", T, "T")]
    return items


def gated_cost(method, N, K, T, a):
    S = N * int(math.log2(N))
    g = sum(c for _, _, c, _ in gate_always_on(N, K))
    p = sum(c for _, _, c, _ in per_activation(method, N, K, T))
    A = 1 + a * T
    gate = g / S
    act = a * p / S
    pm_online = (1 + a * T) * N / S
    pm_posthoc = a * (1 + T) * N / S
    return dict(A_node=A, gate_always_on=gate, per_activation=act, PM_online=pm_online, PM_posthoc=pm_posthoc,
                C_f=A + gate + act + pm_online, C_f_posthoc_pm=A + gate + act + pm_posthoc,
                per_activation_ops=p, gate_ops=g)


def scl_cost(N, K, L, fg_ops=None):
    S = N * int(math.log2(N))
    fg = L * S if fg_ops is None else fg_ops
    pm = L * (N - K) + 2 * L * K
    sel = K * select_cmp(2 * L, L)
    return dict(A_node=fg / S, PM_online=pm / S, select=sel / S, C_f=(fg + pm + sel) / S,
                pm_ops=pm, select_ops=sel, select_per_info_bit=select_cmp(2 * L, L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=1024); ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    N, K = args.N, args.K
    S = N * int(math.log2(N))
    src = OUT / f"N{N}_K{K}_{args.tag}.csv"
    rows_in = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
    out = []
    for r in rows_in:
        m, T, a = r["method"], int(r["T"]), float(r["activation_rate"])
        c = gated_cost(m, N, K, T, a)
        out.append(dict(decoder=f"gated-{m}", N=N, K=K, snr=float(r["snr"]), T=T, L="", activation_rate=a,
                        fer=float(r["fer_end"]), C_m=round(float(r["cost_multiplier"]), 6),
                        A_node=round(c["A_node"], 6), gate_always_on=round(c["gate_always_on"], 6),
                        per_activation=round(c["per_activation"], 6), PM_online=round(c["PM_online"], 6),
                        select="", C_f=round(c["C_f"], 6), PM_posthoc=round(c["PM_posthoc"], 6),
                        C_f_posthoc_pm=round(c["C_f_posthoc_pm"], 6), classification="DERIVED"))
    scl_meta = {}
    for L in (2, 4):
        p = ROOT / "results" / "scl_baseline" / f"scl_N{N}_K{K}_L{L}.csv"
        fg = None
        if p.exists():
            r0 = next(csv.DictReader(open(p, newline="", encoding="utf-8")))
            fg = int(r0["f_ops_per_frame"]) + int(r0["g_ops_per_frame"])
            assert int(r0["pm_ops_per_frame"]) == L * (N - K) + 2 * L * K, "công thức PM của SCL lệch CSV đóng băng"
        c = scl_cost(N, K, L, fg)
        scl_meta[f"L{L}"] = dict(node_ops=fg if fg is not None else L * S, node_ops_source="frozen CSV" if fg is not None else "L*S",
                                 pm_ops=c["pm_ops"], select_ops=c["select_ops"], select_per_info_bit=c["select_per_info_bit"])
        out.append(dict(decoder=f"SCL-{L}", N=N, K=K, snr="", T="", L=L, activation_rate="", fer="", C_m="",
                        A_node=round(c["A_node"], 6), gate_always_on="", per_activation="",
                        PM_online=round(c["PM_online"], 6), select=round(c["select"], 6), C_f=round(c["C_f"], 6),
                        PM_posthoc="", C_f_posthoc_pm="", classification="DERIVED"))
    dst = OUT / f"cost_full_scope_derived_N{N}_K{K}_{args.tag}.csv"
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    comp = dict(
        gate_always_on=[dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in gate_always_on(N, K)],
        per_activation_T4={m: [dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in per_activation(m, N, K, 4)]
                           for m in ("minllr", "dscf", "nn2")},
        gated_formula="C_f = (1 + a*T) + G/S + a*P(T)/S + (1 + a*T)*N/S ; G = gate ops, P(T) = per-activation ops",
        scl_formula="C_f = node/S + [L*(N - K) + 2*L*K]/S + K*select(2L, L)/S",
        scl=scl_meta)
    meta = dict(classification="DERIVED — formula-based operation count; not a measurement; not area, energy or latency",
                source=src.name, N=N, K=K, S=S, unit="one SC pass = N*log2(N) node operations; every arithmetic operation weighs 1",
                comparison_counts=dict(sort="n*ceil(log2 n) - 2^ceil(log2 n) + 1", select="(n - 1) + (m - 1)*ceil(log2 n)",
                                       topm="min(sort(n), select(n, m))", sort_K=sort_cmp(K), sort_32=sort_cmp(C_POOL)),
                pm_convention="online: every SC pass updates the path metric at all N bits; PM_posthoc column = activated frames only",
                not_counted=["memory access", "control", "bit operations (partial sums)", "SCL path copying"],
                differences_from_20261127=["SCL selection counted in comparisons (was one op per information bit in the lean column)",
                                           "path metric charged on every pass (was activated frames only)",
                                           "gate quantiles by partial selection of K/2 + 1 order statistics (was a full sort)",
                                           "single convention; the 'coded' column is dropped"],
                components=comp, schema_version="cost-full-scope-2")
    (OUT / f"cost_full_scope_derived_N{N}_K{K}_{args.tag}.meta.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    g = sum(c for _, _, c, _ in gate_always_on(N, K))
    print(f"# saved {dst.name} (+meta); S = {S}; gate always-on {g} ops = {g / S:.4f} SC")
    for m in ("minllr", "dscf", "nn2"):
        p4 = sum(c for _, _, c, _ in per_activation(m, N, K, 4))
        print(f"   per activation T=4 {m:>6}: {p4} ops = {p4 / S:.4f} SC")
    for r in out:
        if r["T"] in (4, "") and (r["snr"] == "" or r["decoder"] in ("gated-dscf", "gated-dscf_a", "gated-nn2")):
            print(f" {r['decoder']:>13} {str(r['snr']):>4} : A {r['A_node']:.3f} gate {r['gate_always_on'] or 0:.3f} act {r['per_activation'] or 0:.3f} "
                  f"PM {r['PM_online']:.3f} sel {r['select'] or 0:.3f} → C_f {r['C_f']:.3f}   (C_m {r['C_m']})")


if __name__ == "__main__":
    main()

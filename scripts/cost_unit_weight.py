"""Phép đếm phép toán CHUẨN HOÁ, TRỌNG SỐ ĐƠN VỊ — bản 3 (DERIVED, EXP-024, 01/12/2026).

Thay `cost_full_scope.py` (bản 2, EXP-021) cho bản thảo P01 v7.4. Lý do: người hướng dẫn (nhận xét về v7.3)
yêu cầu (i) không gọi đây là "đếm đầy đủ mọi phép số học" — đây là số đếm CHUẨN HOÁ theo một lượt SC trong đó
mỗi LOẠI phép có trọng số 1; (ii) rà lại độ lệch chuẩn, trích đặc trưng, hàm kích hoạt, cộng độ lệch, cập nhật
path metric; (iii) kiểm độ nhạy theo trọng số; (iv) nói rõ số đếm SCL là công thức hay số thực.

SÁU LOẠI PHÉP (mỗi loại một trọng số; mặc định 1):
    node  phép nút f hoặc g của SC (đơn vị: một lượt SC có S = N·log2 N phép nút)
    pm    cập nhật path metric tại một vị trí = một lần tra bảng cộng dồn (như MAC là nhân cộng dồn)
    mac   nhân–cộng dồn, phép nhân, bình phương, căn
    cmp   so sánh (kể cả ReLU = so với 0, đếm ngưỡng, chọn/sắp xếp)
    add   cộng/trừ
    lut   tra bảng (softplus của metric DSCF, log1p của đặc trưng)
KHÔNG đếm: truy cập bộ nhớ, điều khiển, phép bit (tổng riêng phần), sao chép đường của SCL, đọc bảng hằng số
(độ tin cậy GA, chỉ số vị trí). Đây KHÔNG phải diện tích, năng lượng hay độ trễ.

SỬA so với bản 2 (mỗi chỗ là một thiếu sót tìm thấy khi rà theo nhận xét):
    1. độ lệch chuẩn của K giá trị: 2K + 3 (K bình phương, K − 1 phép cộng dồn, 1 phép chia cho K, 1 bình phương
       trung bình, 1 phép trừ, 1 căn) — bản 2 ghi 2K + 1 (thiếu phép chia và phép trừ);
    2. cổng logistic: 12 MAC + 1 phép so với ngưỡng = 13 — bản 2 ghi 12 (thiếu phép so; chuẩn hoá đặc trưng, hệ số
       Platt và độ lệch gộp được vào trọng số và ngưỡng nên không tốn phép);
    3. SCL: thêm L − 1 phép so chọn đường có PM nhỏ nhất ở cuối (bộ có cổng đã đếm T phép so PM ở đầu ra).
KHÔNG đổi (đã rà, giữ và nói rõ): độ lệch của lớp ẩn nạp sẵn vào bộ cộng dồn của MAC (0 phép; biến thể "đếm độ
lệch" có trong bảng độ nhạy); độ lệch đầu ra của bộ xếp hạng giống nhau ở mọi ứng viên nên bỏ; ReLU = 1 phép so;
đặc trưng của bộ xếp hạng = 66 tra bảng + 33 phép nhân; cập nhật PM = 1 phép loại `pm` tại mỗi vị trí cho MỌI bộ
giải mã (SCL: 2L cập nhật tại bit thông tin, L tại bit đóng băng — đúng số phép hiện thực trong polarlib.scl).

SỐ ĐẾM SCL là CÔNG THỨC cho bộ giải mã mang đủ L đường từ bit đầu tiên (đúng như polarlib.scl: bộ đếm của mô
phỏng cho đúng L·S phép nút). Biến thể `late`: đường thứ l chỉ bắt đầu ở bit thông tin thứ ⌈log2 l⌉ (trước đó
các đường trùng nhau) — báo riêng, không dùng làm số chính.

    python3 scripts/cost_unit_weight.py --tag 20261201          (ghi results/review_checks/cost_unit_weight_*.json/.csv)
"""
from __future__ import annotations

import argparse, csv, itertools, json, math, pathlib, sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review_checks"
KINDS = ("node", "pm", "mac", "cmp", "add", "lut")
UNIT = {k: 1.0 for k in KINDS}
C_POOL, N_DSCF, HID, D_IN = 32, 8, 24, 10


def clog(n):
    return math.ceil(math.log2(n))


def sort_cmp(n):
    return n * clog(n) - 2 ** clog(n) + 1


def select_cmp(n, m):
    return (n - 1) + (m - 1) * clog(n)


def topm(n, m):
    return min(sort_cmp(n), select_cmp(n, m))


def S_of(N):
    return N * int(math.log2(N))


def gate_items(gate, N, K):
    """[(tên, loại, số phép, công thức)] — chạy ở MỌI khung."""
    if gate == "none":
        return []
    if gate == "H":                                   # ngưỡng trên độ lớn LLR lá nhỏ nhất
        return [("gate H: min of K leaf magnitudes", "cmp", K - 1, "K - 1"),
                ("gate H: threshold comparison", "cmp", 1, "1")]
    assert gate == "L12"
    q = K // 2 + 1                                    # trung vị nội suy cần K/2 + 1 giá trị nhỏ nhất
    return [
        ("gate: min of K leaf magnitudes", "cmp", K - 1, "K - 1"),
        ("gate: sum of K leaf magnitudes (mean)", "add", K - 1, "K - 1"),
        ("gate: std - K squares, scaling by 1/K, squared mean, square root", "mac", K + 3, "K + 3"),
        ("gate: std - accumulate K squares, subtract", "add", K, "K"),
        ("gate: three threshold counts", "cmp", 3 * K, "3K"),
        ("gate: order statistics for the 5/10/25/50 % quantiles", "cmp", topm(K, q), "sel(K, K/2 + 1)"),
        ("gate: four quantile interpolations", "mac", 4, "4"),
        ("gate: min of N channel magnitudes", "cmp", N - 1, "N - 1"),
        ("gate: sum of N channel magnitudes (mean)", "add", N - 1, "N - 1"),
        ("gate: 12-input inner product (standardisation, Platt scaling and bias folded)", "mac", 12, "12"),
        ("gate: threshold comparison", "cmp", 1, "1"),
    ]


def act_items(rule, N, K, T, count_bias=False):
    """Mỗi khung kích hoạt, KHÔNG kể T lượt SC và cập nhật PM của chúng."""
    assert rule in ("D", "R")
    it = [("metric: K softplus look-ups", "lut", K, "K"),
          ("metric: prefix sums and K additions", "add", 2 * K - 1, "2K - 1")]
    if rule == "D":
        it += [("D: select the T smallest metric values", "cmp", topm(K, T), "sel(K, T)")]
    else:
        it += [("R: full sort of K metric values (global rank feature, 8 smallest)", "cmp", sort_cmp(K), "sort(K)"),
               ("R: pool merge, de-duplication and back-fill", "cmp", N_DSCF + N_DSCF * clog(C_POOL), "8 + 8*5"),
               ("R: candidate features, 66 look-ups", "lut", 2 * C_POOL + 2, "2*32 + 2"),
               ("R: candidate features, 33 multiplications", "mac", C_POOL + 1, "32 + 1"),
               ("R: network multiply-accumulates", "mac", C_POOL * (D_IN * HID + HID), "32*(10*24 + 24)"),
               ("R: hidden ReLU", "cmp", C_POOL * HID, "32*24"),
               ("R: select the T best of 32 scores", "cmp", topm(C_POOL, T), "sel(32, T)")]
        if count_bias:
            it += [("R: hidden bias additions (sensitivity variant)", "add", C_POOL * HID, "32*24")]
    it += [("output: T path-metric comparisons", "cmp", T, "T")]
    return it


def wsum(items, w):
    return sum(w[k] * c for _, k, c, _ in items)


def gated_cf(gate, rule, N, K, T, a, w=UNIT, count_bias=False):
    """C_f của bộ có cổng, đơn vị = một lượt SC (S phép nút có trọng số w['node'])."""
    S = S_of(N); unit = w["node"] * S
    passes = (1 + a * T) * (w["node"] * S + w["pm"] * N)
    return (passes + wsum(gate_items(gate, N, K), w) + a * wsum(act_items(rule, N, K, T, count_bias), w)) / unit


def gated_parts(gate, rule, N, K, T, a, w=UNIT):
    S = S_of(N); unit = w["node"] * S
    return dict(node=1 + a * T, pm=(1 + a * T) * w["pm"] * N / unit, gate=wsum(gate_items(gate, N, K), w) / unit,
                per_activation=a * wsum(act_items(rule, N, K, T), w) / unit)


def breakeven(gate, rule, N, K, T, target, w=UNIT):
    """tỉ lệ kích hoạt a* giải C_f(a*) = target."""
    c0 = gated_cf(gate, rule, N, K, T, 0.0, w); c1 = gated_cf(gate, rule, N, K, T, 1.0, w)
    return (target - c0) / (c1 - c0)


def ops_until_leaf(N, i_last):
    """số phép nút mà MỘT đường thực hiện để có LLR của các lá 0…i_last."""
    tot = 0
    for i in range(i_last + 1):
        tot += (N - 1) if i == 0 else 2 ** (((i & -i).bit_length() - 1) + 1) - 1
    return tot


def scl_items(N, K, L, info=None, late=False):
    """late=True cần `info` (chỉ số tăng dần của K bit thông tin): đường l bắt đầu ở bit thông tin thứ ⌈log2 l⌉."""
    S = S_of(N)
    node, pm, sel = L * S, L * (N - K) + 2 * L * K, K * select_cmp(2 * L, L)
    if late:
        assert info is not None
        for l in range(2, L + 1):
            j = clog(l) - 1                            # 0-based: bit thông tin thứ ⌈log2 l⌉
            i0 = int(info[j])
            node -= ops_until_leaf(N, i0)
            pm -= (i0 - j) + 2 * j                     # cập nhật PM của đường đó tại các vị trí trước i0
        for j in range(clog(L)):                       # trước khi đủ L đường: 2·2^j ứng viên ≤ L, không cần chọn
            if 2 * 2 ** j <= L:
                sel -= select_cmp(2 * L, L)
    return [("SCL: node operations", "node", node, "L*S" if not late else "L*S - late start"),
            ("SCL: path-metric updates", "pm", pm, "L(N - K) + 2LK" if not late else "L(N - K) + 2LK - late start"),
            ("SCL: keep L of 2L paths at every information bit", "cmp", sel, "K*sel(2L, L)" if not late else "K*sel(2L, L) - late start"),
            ("SCL: final choice of the smallest path metric", "cmp", L - 1, "L - 1")]


def scl_cf(N, K, L, w=UNIT, info=None, late=False):
    return wsum(scl_items(N, K, L, info, late), w) / (w["node"] * S_of(N))


def cm(N, K, rule, a, T):
    """bộ đếm gắn trong mô phỏng (như regime_study): 12 MAC của cổng + a·(K tra bảng [+ 8448 MAC])."""
    S = S_of(N); extra = K + (C_POOL * (D_IN * HID + HID) if rule == "R" else 0)
    return (S * (1 + a * T) + 12 + a * extra) / S


def sensitivity(N, K, T, acts, info):
    """243 tổ hợp trọng số (mỗi loại khác node ∈ {1/2, 1, 2}). acts: {snr: a} của cổng L12 trên luồng thử."""
    grid = (0.5, 1.0, 2.0); rows = []
    for combo in itertools.product(grid, repeat=5):
        w = dict(node=1.0, **dict(zip(("pm", "mac", "cmp", "add", "lut"), combo)))
        s2 = scl_cf(N, K, 2, w)
        r = dict(w=w, gate_L12=wsum(gate_items("L12", N, K), w) / S_of(N), gate_H=wsum(gate_items("H", N, K), w) / S_of(N), scl2=s2, scl4=scl_cf(N, K, 4, w),
                 scl2_late=scl_cf(N, K, 2, w, info, True),
                 be_L12_D=breakeven("L12", "D", N, K, T, s2, w), be_L12_R=breakeven("L12", "R", N, K, T, s2, w),
                 be_H_D=breakeven("H", "D", N, K, T, s2, w), be_H_R=breakeven("H", "R", N, K, T, s2, w),
                 over_R=(wsum(act_items("R", N, K, T), w) - wsum(act_items("D", N, K, T), w)) / S_of(N))
        for s, a in acts.items():
            for g in ("L12", "H"):
                for rule in ("D", "R"):
                    r[f"cf_{g}_{rule}_{s:g}"] = gated_cf(g, rule, N, K, T, a, w)
        rows.append(r)
    return rows


def summarise(rows, acts):
    keys = [k for k in rows[0] if k != "w"]
    out = {k: dict(unit=next(r[k] for r in rows if all(v == 1.0 for v in r["w"].values())), min=min(r[k] for r in rows), max=max(r[k] for r in rows)) for k in keys}
    order = {}
    for s in acts:
        t = f"{s:g}"
        order[t] = dict(
            scl2_below_L12_D=sum(r["scl2"] < r[f"cf_L12_D_{t}"] for r in rows), L12_D_below_L12_R=sum(r[f"cf_L12_D_{t}"] < r[f"cf_L12_R_{t}"] for r in rows),
            H_D_below_scl2=sum(r[f"cf_H_D_{t}"] < r["scl2"] for r in rows), H_R_below_scl2=sum(r[f"cf_H_R_{t}"] < r["scl2"] for r in rows),
            H_D_below_L12_D=sum(r[f"cf_H_D_{t}"] < r[f"cf_L12_D_{t}"] for r in rows), combos=len(rows))
    return out, order


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    ap.add_argument("--N", type=int, default=1024); ap.add_argument("--K", type=int, default=512); ap.add_argument("--design", type=float, default=2.0)
    args = ap.parse_args(); N, K, T = args.N, args.K, 4; S = S_of(N)
    sys.path.insert(0, str(ROOT / "code"))
    from polarlib import construct_ga
    info, _, _ = construct_ga(N, K, args.design, K / N)
    rs = ROOT / "results" / "regime_study" / f"N{N}_K{K}_20261128.csv"
    acts = {}
    for r in csv.DictReader(open(rs, newline="", encoding="utf-8")):
        acts[float(r["snr"])] = float(r["activation_rate"])
    comp = dict(gate_L12=[dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in gate_items("L12", N, K)],
                gate_H=[dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in gate_items("H", N, K)],
                per_activation_T4={r: [dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in act_items(r, N, K, T)] for r in ("D", "R")},
                per_pass=[dict(item="node operations", kind="node", ops=S, formula="N*log2(N)"), dict(item="path-metric update", kind="pm", ops=N, formula="N")],
                scl={f"L{L}": [dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in scl_items(N, K, L)] for L in (2, 4)},
                scl_late={f"L{L}": [dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in scl_items(N, K, L, info, True)] for L in (2, 4)})
    v2 = dict(G=8460, P_D=2077, P_R=15045)                    # bản 2 (cost_full_scope.py), để ghi chỗ khác
    G = sum(c for _, _, c, _ in gate_items("L12", N, K)); PD = sum(c for _, _, c, _ in act_items("D", N, K, T)); PR = sum(c for _, _, c, _ in act_items("R", N, K, T))
    if (N, K) == (1024, 512):
        assert (G, PD, PR) == (8463, 2077, 15045), (G, PD, PR)
    rows = sensitivity(N, K, T, acts, info); summ, order = summarise(rows, acts)
    unit = dict(S=S, gate_L12_ops=G, gate_H_ops=K, P_D_T4=PD, P_R_T4=PR, scl2=scl_cf(N, K, 2), scl4=scl_cf(N, K, 4),
                scl2_late=scl_cf(N, K, 2, UNIT, info, True), scl4_late=scl_cf(N, K, 4, UNIT, info, True), first_info_bits=[int(x) for x in info[:3]],
                node_ops_before_first_split=ops_until_leaf(N, int(info[0])),
                breakeven=dict(L12_D=breakeven("L12", "D", N, K, T, scl_cf(N, K, 2)), L12_R=breakeven("L12", "R", N, K, T, scl_cf(N, K, 2)),
                               H_D=breakeven("H", "D", N, K, T, scl_cf(N, K, 2)), H_R=breakeven("H", "R", N, K, T, scl_cf(N, K, 2)),
                               H_D_vs_late=breakeven("H", "D", N, K, T, scl_cf(N, K, 2, UNIT, info, True)),
                               L12_D_vs_late=breakeven("L12", "D", N, K, T, scl_cf(N, K, 2, UNIT, info, True))),
                bias_variant=dict(P_R_T4_with_bias=sum(c for _, _, c, _ in act_items("R", N, K, T, True)),
                                  cf_R_2dB=gated_cf("L12", "R", N, K, T, acts[2.0]), cf_R_2dB_with_bias=gated_cf("L12", "R", N, K, T, acts[2.0], count_bias=True)),
                pm_weight2=dict(scl2=scl_cf(N, K, 2, dict(UNIT, pm=2.0)), cf_L12_D_2dB=gated_cf("L12", "D", N, K, T, acts[2.0], dict(UNIT, pm=2.0)),
                                be_L12_D=breakeven("L12", "D", N, K, T, scl_cf(N, K, 2, dict(UNIT, pm=2.0)), dict(UNIT, pm=2.0))))
    meta = dict(classification="DERIVED - normalized unit-weight operation count; a formula, not a measurement; not area, energy or latency",
                schema_version="cost-unit-weight-3", N=N, K=K, T=T, kinds=list(KINDS), activation_L12=acts, components=comp, unit_weights=unit,
                changes_from_cost_full_scope_2=["std: 2K + 3 (was 2K + 1: scaling by 1/K and the subtraction were missing)",
                                                "logistic gate: 12 MAC + 1 threshold comparison (the comparison was missing)",
                                                "SCL: L - 1 final path-metric comparisons added"],
                v2_reference=v2, not_counted=["memory access", "control", "bit operations (partial sums)", "SCL path copying", "constant-table reads"],
                scl_count="formula for a decoder that carries L paths from the first bit (as polarlib.scl does; its counters give exactly L*S node operations); "
                          "'late' = path l starts at information bit ceil(log2 l)",
                sensitivity=dict(grid=[0.5, 1.0, 2.0], kinds_varied=["pm", "mac", "cmp", "add", "lut"], combos=len(rows), summary=summ, orderings=order))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"cost_unit_weight_N{N}_K{K}_{args.tag}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    with open(OUT / f"cost_unit_weight_sensitivity_N{N}_K{K}_{args.tag}.csv", "w", newline="", encoding="utf-8") as fh:
        keys = [k for k in rows[0] if k != "w"]; wr = csv.writer(fh); wr.writerow(["w_pm", "w_mac", "w_cmp", "w_add", "w_lut"] + keys)
        for r in rows:
            wr.writerow([r["w"][k] for k in ("pm", "mac", "cmp", "add", "lut")] + [f"{r[k]:.6f}" for k in keys])
    print(f"S = {S}; gate L12 {G} ops = {G / S:.4f} SC (v2: {v2['G']}); gate H {K} ops = {K / S:.4f}; P_D {PD}; P_R {PR}")
    print(f"SCL-2 {unit['scl2']:.4f} (late start {unit['scl2_late']:.4f}); SCL-4 {unit['scl4']:.4f} (late {unit['scl4_late']:.4f}); break-even {unit['breakeven']}")
    for k in ("gate_L12", "gate_H", "scl2", "be_L12_D", "be_L12_R", "be_H_D", "be_H_R", "over_R", "cf_L12_D_2", "cf_L12_R_2", "cf_H_D_2"):
        print(f"  {k:12s} unit {summ[k]['unit']:.4f}  range [{summ[k]['min']:.4f}, {summ[k]['max']:.4f}]")
    print("orderings (number of the 243 weightings in which the inequality holds):", json.dumps(order))


if __name__ == "__main__":
    main()

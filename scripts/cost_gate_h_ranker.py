"""EXP-025 (04/12/2026) — phép đếm của bộ xếp hạng R khi đứng sau cổng H: thống kê khung KHÔNG còn được dùng chung (DERIVED).

Nhận xét của người hướng dẫn về P01 v7.4 (Bảng II, dòng "R: sort, pool, features"): giải thích hằng số 48 và 99; kiểm lại chi phí
trích đặc trưng và chọn ứng viên khi thay cổng logistic bằng cổng ngưỡng H, vì khi đó không còn đủ thống kê dùng chung.

Rà mã (polarlib/features.py, build_features): ba đặc trưng mức khung của R dùng
    trung bình của |Λ_i| trên tập thông tin   (đặc trưng 0: |Λ_i| / trung bình; đặc trưng 5: ln(1 + trung bình))
    giá trị nhỏ nhất của |Λ_i|                (đặc trưng 6)
    tỉ lệ vị trí có |Λ_i| < 1                 (đặc trưng 7)
Sau cổng logistic cả ba đã được cổng tính ở MỌI khung (dòng "minima, sums, counts") nên bản 3 (cost_unit_weight.py) không tính
lại — đúng quy ước "việc dùng chung đếm một lần". Sau cổng H chỉ có giá trị nhỏ nhất; tổng (K − 1 phép cộng) và bộ đếm ngưỡng 1
(K phép so) phải tính ở mỗi khung kích hoạt. Bản 3 đã KHÔNG tính 2K − 1 phép này cho tổ hợp (cổng H, luật R): điểm hoà vốn
23,9 % của bản thảo v7.4–v7.6 vì thế lạc quan. Script này tính lại; các luật DSCF không dùng thống kê khung nên không đổi.

Hằng số của dòng "R: sort, pool, features" (đã có trong cost_unit_weight.act_items, ghi lại ở đây cho rõ):
    48 = 8 + 8·⌈log2 32⌉ phép so: gộp 8 vị trí có metric nhỏ nhất vào 24 vị trí có |Λ| nhỏ nhất (mỗi vị trí một lần dò nhị phân
         trong danh sách 32 phần tử đã sắp, 5 phép so) và 8 phép so để bù cho đủ 32;
    99 = 66 tra bảng (ln(1 + ·) của |Λ_i| và của metric tại 32 ứng viên, của trung bình và của giá trị nhỏ nhất)
         + 33 phép nhân (nghịch đảo của trung bình, rồi 32 phép chia |Λ_i| cho trung bình).

    python3 scripts/cost_gate_h_ranker.py --tag 20261204     → results/review_checks/cost_gate_h_ranker_N1024_K512_20261204.json
"""
from __future__ import annotations
import argparse, csv, itertools, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cost_unit_weight as cu

OUT = ROOT / "results" / "review_checks"


def stats_items(K):
    """thống kê khung của R mà cổng H không cung cấp — mỗi khung kích hoạt."""
    return [("R behind gate H: sum of K leaf magnitudes (mean)", "add", K - 1, "K - 1"),
            ("R behind gate H: count of leaf magnitudes below 1", "cmp", K, "K")]


def act_items_h(rule, N, K, T):
    it = cu.act_items(rule, N, K, T)
    return it + stats_items(K) if rule == "R" else it


def gated_cf_h(rule, N, K, T, a, w=cu.UNIT):
    S = cu.S_of(N); unit = w["node"] * S
    return ((1 + a * T) * (w["node"] * S + w["pm"] * N) + cu.wsum(cu.gate_items("H", N, K), w) + a * cu.wsum(act_items_h(rule, N, K, T), w)) / unit


def breakeven_h(rule, N, K, T, target, w=cu.UNIT):
    c0 = gated_cf_h(rule, N, K, T, 0.0, w); c1 = gated_cf_h(rule, N, K, T, 1.0, w)
    return (target - c0) / (c1 - c0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
    N, K, T = 1024, 512, 4; S = cu.S_of(N); scl2 = cu.scl_cf(N, K, 2)
    old = json.loads((OUT / "cost_unit_weight_N1024_K512_20261201.json").read_text(encoding="utf-8"))
    A4 = json.loads((OUT / "analysis_20261201.json").read_text(encoding="utf-8"))
    PR = sum(c for _, _, c, _ in cu.act_items("R", N, K, T)); PRH = sum(c for _, _, c, _ in act_items_h("R", N, K, T)); extra = sum(c for _, _, c, _ in stats_items(K))
    assert PR == old["unit_weights"]["P_R_T4"] == 15045 and extra == 2 * K - 1 and PRH == PR + extra
    be_old = cu.breakeven("H", "R", N, K, T, scl2); assert abs(be_old - old["unit_weights"]["breakeven"]["H_R"]) < 1e-12
    assert abs(breakeven_h("D", N, K, T, scl2) - old["unit_weights"]["breakeven"]["H_D"]) < 1e-12              # luật DSCF: không đổi
    be_new = breakeven_h("R", N, K, T, scl2)
    pool = [dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in cu.act_items("R", N, K, T) if "pool merge" in n or "candidate features" in n]
    assert [p["ops"] for p in pool] == [48, 66, 33]
    grid = (0.5, 1.0, 2.0); bes = []
    for combo in itertools.product(grid, repeat=5):
        w = dict(node=1.0, **dict(zip(("pm", "mac", "cmp", "add", "lut"), combo))); bes.append(breakeven_h("R", N, K, T, cu.scl_cf(N, K, 2, w), w))
    pts = {}
    for s in ("1.5", "2", "2.5", "3"):
        g = A4["points"][s]["P4_gates"]; row = {}
        for gate in ("Hr", "Ha"):
            act = g[gate]["activation"]; row[gate] = dict(activation=act, C_f_T={})
            for Tt in range(1, 9):
                unc = cu.gated_cf("H", "R", N, K, Tt, act); new = gated_cf_h("R", N, K, Tt, act)
                assert abs(unc - g[gate]["R"]["C_f_T"][str(Tt)]) < 1e-9, (s, gate, Tt)                    # tái lập số của EXP-024 (chưa tính thống kê khung)
                assert abs(new - unc - act * extra / S) < 1e-12
                row[gate]["C_f_T"][str(Tt)] = dict(as_in_exp024=unc, with_frame_statistics=new)
            for Tt in range(1, 9):                                                                          # luật DSCF sau cổng H: khớp EXP-024, không đổi
                assert abs(gated_cf_h("D", N, K, Tt, act) - g[gate]["Da"]["C_f_T"][str(Tt)]) < 1e-9
        pts[s] = row
    res = dict(purpose="EXP-025: operation count of the ranker R behind gate H when its frame statistics are no longer shared with the gate",
               classification="DERIVED - normalized unit-weight operation count; a formula, not a measurement; not area, energy or latency",
               schema_version="cost-gate-h-ranker-1", N=N, K=K, T=T, S=S,
               finding="cost_unit_weight.py (version 3) did not charge the mean and the count below 1 of the leaf magnitudes to R behind gate H; "
                       "behind the logistic gate they are computed by the gate on every frame and counted once",
               frame_statistics_not_supplied_by_gate_H=[dict(item=n, kind=k, ops=c, formula=f) for n, k, c, f in stats_items(K)],
               P_R_T4=dict(behind_logistic_gate=PR, behind_gate_H=PRH, extra=extra, behind_logistic_gate_sc=PR / S, behind_gate_H_sc=PRH / S),
               breakeven_against_scl2=dict(H_R_as_in_exp024=be_old, H_R_with_frame_statistics=be_new, H_D_unchanged=breakeven_h("D", N, K, T, scl2), scl2=scl2),
               breakeven_H_R_over_243_weightings=dict(min=min(bes), max=max(bes), combos=len(bes)),
               constants_of_the_row_sort_pool_features=dict(rows=pool, explanation={
                   "48": "8 + 8*ceil(log2 32) comparisons: binary insertion of the 8 positions of smallest metric into the sorted 32-entry list and 8 comparisons for the back-fill",
                   "99": "66 look-ups (ln(1 + x) of the leaf magnitude and of the metric at 32 candidates, of the frame mean and of the frame minimum) + 33 multiplications "
                         "(one reciprocal of the frame mean and 32 normalizations by it)"}),
               points=pts)
    out = OUT / f"cost_gate_h_ranker_N{N}_K{K}_{a.tag}.json"; out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"P_R(T=4): {PR} -> {PRH} behind gate H (+{extra}); break-even H+R against SCL-2: {100 * be_old:.2f} % -> {100 * be_new:.2f} %; "
          f"range over 243 weightings {100 * min(bes):.1f}..{100 * max(bes):.1f} %")
    for s in pts:
        r = pts[s]["Hr"]["C_f_T"]; print(f"  {s} dB Hr: a = {pts[s]['Hr']['activation']:.4f}; C_f(R, T=4) {r['4']['as_in_exp024']:.4f} -> {r['4']['with_frame_statistics']:.4f}; T=8 {r['8']['as_in_exp024']:.4f} -> {r['8']['with_frame_statistics']:.4f}")
    print("# saved", out.name)


if __name__ == "__main__":
    main()

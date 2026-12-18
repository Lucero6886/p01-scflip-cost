"""Mỗi LỖI đã sửa trong sổ ghi việc → một phép thử tính chất (C-105, 02/12/2026).

Bảng đối chiếu lỗi ↔ phép thử nằm ở docs/thesis/bat-bien-va-gioi-han.md, mục 5. Các lỗi đã có phép thử trong
test_invariants.py: C-001 (INV-07), C-009 (INV-18), C-012 (INV-19), API hợp nhất (INV-20), "CI degenerate" (INV-25),
đồng nhất thức PM và ML trên danh sách của C-096 (INV-08, INV-10, INV-15). Tệp này phủ phần còn lại.

Chạy (không cần pytest; nút KIEM-TRA tự chạy tệp này):  cd research/code && python tests/test_ledger_bugs.py
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "code", ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cost_unit_weight as cu  # noqa: E402
from polarlib import awgn_llr, construct_ga, ebn0_to_sigma, encode  # noqa: E402
from polarlib.scl import SCLDecoder, select_path_ca  # noqa: E402
from polarlib.stats import PairedBinaryCounts, mcnemar_exact  # noqa: E402
from src.neural.failure_detector import weighted_metrics, weighted_roc  # noqa: E402


# --------------------------------------------------------------------------- C-002: chọn đường CA-SCL khi mọi đường trượt CRC
class _FakeCRC:
    def __init__(self, ok, k):
        self.ok, self.k = ok, k

    def check(self, info_bits):
        return self.ok


def test_c002_ca_selection_is_min_pm_among_passing_else_global_min_pm():
    """C-002: 'PM + 1e12' ở float32 làm mọi PM chìm dưới độ phân giải ⇒ argmin thoái hoá về đường 0.
    Tính chất: nếu có đường qua CRC thì chọn PM nhỏ nhất TRONG các đường qua; nếu không thì PM nhỏ nhất toàn cục."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        B, L, N, K = int(rng.integers(1, 30)), int(rng.integers(1, 9)), 16, 8
        U = rng.integers(0, 2, (B, L, N), dtype=np.uint8)
        PM = (rng.random((B, L)) * 10.0 ** rng.integers(-2, 4)).astype(np.float32)
        ok = rng.random((B, L)) < rng.choice([0.0, 0.3, 1.0])
        _, diag = select_path_ca(U, PM, np.arange(K), crc=_FakeCRC(ok, K))
        for b in range(B):
            cand = np.where(ok[b])[0] if ok[b].any() else np.arange(L)
            assert diag["sel"][b] in cand and PM[b, diag["sel"][b]] == PM[b, cand].min()
            assert diag["fallback_minpm"][b] == (not ok[b].any())
    PM = np.array([[5.0, 1.0, 3.0]], dtype=np.float32)                 # cách làm cũ: thoái hoá về đường 0
    assert int(np.argmin(PM + np.float32(1e12), axis=1)[0]) == 0 != int(np.argmin(PM, axis=1)[0])


# --------------------------------------------------------------------------- C-004, C-086: chiều của AUROC và quy ước ngưỡng
def test_c004_auroc_reverses_exactly_when_the_score_is_negated():
    """C-004: mỗi đặc trưng phải khai CHIỀU (giá trị cao ⇒ lỗi hay ngược lại). Tính chất: AUROC(p) + AUROC(−p) = 1 khi điểm
    số không trùng nhau; điểm số tách hoàn toàn cho AUROC = 1."""
    rng = np.random.default_rng(4)
    for _ in range(50):
        n = int(rng.integers(20, 400))
        p = rng.random(n); y = (rng.random(n) < 0.3).astype(int); w = rng.uniform(0.5, 3.0, n)
        if y.min() == y.max():
            continue
        auc = weighted_roc(p, y, w)[2]
        assert 0.0 <= auc <= 1.0 and abs(auc + weighted_roc(-p, y, w)[2] - 1.0) < 1e-9
    y = np.array([0, 0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert abs(weighted_roc(p, y, np.ones(5))[2] - 1.0) < 1e-12


def test_c086_gate_threshold_is_strict_and_monotone():
    """C-086: cổng mở khi p > η (BẤT ĐẲNG THỨC CHẶT). Tính chất: p = η thì không mở; η tăng thì tỉ lệ kích hoạt và recall
    không tăng."""
    rng = np.random.default_rng(86)
    p = rng.random(2000); y = (rng.random(2000) < 0.2).astype(int); w = np.ones(2000)
    eta = float(p[17])
    m = weighted_metrics(p, y, w, eta)
    assert abs(m["activation_rate"] - np.mean(p > eta)) < 1e-12 and np.mean(p > eta) < np.mean(p >= eta)
    prev = None
    for e in np.linspace(0, 1, 41):
        m = weighted_metrics(p, y, w, e)
        if prev is not None:
            assert m["activation_rate"] <= prev["activation_rate"] + 1e-12 and m["recall"] <= prev["recall"] + 1e-12
        prev = m


# --------------------------------------------------------------------------- C-096, C-104: phép đếm trọng số đơn vị
class Ops:
    """bộ đếm của một cài đặt THẲNG (không tối ưu) — để số đếm trong bài là số phép của một thuật toán có thật."""

    def __init__(self):
        self.n = dict(cmp=0, add=0, mac=0)

    def lt(self, a, b):
        self.n["cmp"] += 1
        return a < b


def _tournament_smallest(xs, m, ops):
    """m phần tử nhỏ nhất bằng cây đấu loại: (n − 1) phép so cho phần tử đầu, mỗi phần tử sau ≤ ⌈log2 n⌉ phép so."""
    n = len(xs)
    size = 1 << cu.clog(n) if n > 1 else 1
    INF = float("inf")
    leaf = list(xs) + [INF] * (size - n)
    tree = [None] * size + list(range(size))

    def play(i, j):
        if leaf[i] == INF:
            return j
        if leaf[j] == INF:
            return i
        return i if not ops.lt(leaf[j], leaf[i]) else j

    for k in range(size - 1, 0, -1):
        tree[k] = play(tree[2 * k], tree[2 * k + 1])
    out = []
    for r in range(m):
        w = tree[1]
        out.append(leaf[w])
        if r == m - 1:
            break                                                # sau phần tử cuối không cần đấu lại
        leaf[w] = INF
        k = (size + w) // 2
        while k >= 1:
            tree[k] = play(tree[2 * k], tree[2 * k + 1])
            k //= 2
    return out


def _merge_sort(xs, ops):
    if len(xs) <= 1:
        return list(xs)
    h = len(xs) // 2
    a, b = _merge_sort(xs[:h], ops), _merge_sort(xs[h:], ops)
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if ops.lt(b[j], a[i]):
            out.append(b[j]); j += 1
        else:
            out.append(a[i]); i += 1
    return out + a[i:] + b[j:]


def test_c104_selection_and_sort_counts_are_achieved_by_real_algorithms():
    """C-104 (nhận xét 21, 24): sel(n, m) và sort(n) trong phép đếm là SỐ PHÉP SO CỦA THUẬT TOÁN CÓ THẬT, không phải ước
    lượng bậc: cây đấu loại không bao giờ vượt sel(n, m); merge sort không bao giờ vượt sort(n) và ĐẠT đúng sort(n) với n ≤ 7
    (vét cạn mọi hoán vị)."""
    rng = np.random.default_rng(104)
    for _ in range(300):
        n = int(rng.integers(2, 200)); m = int(rng.integers(1, n + 1))
        xs = list(rng.random(n))
        ops = Ops()
        assert _tournament_smallest(xs, m, ops) == sorted(xs)[:m]
        assert ops.n["cmp"] <= cu.select_cmp(n, m)
        ops = Ops()
        assert _merge_sort(xs, ops) == sorted(xs) and ops.n["cmp"] <= cu.sort_cmp(n)
    for n in range(2, 8):
        worst = 0
        for perm in itertools.permutations(range(n)):
            ops = Ops(); _merge_sort(list(perm), ops); worst = max(worst, ops.n["cmp"])
        assert worst == cu.sort_cmp(n)
    assert cu.topm(512, 4) == cu.select_cmp(512, 4) < cu.sort_cmp(512)


def test_c104_gate_statistics_count_matches_a_straight_implementation():
    """C-104: ba chỗ đếm thiếu đã sửa (độ lệch chuẩn 2K + 3; thêm 1 phép so ngưỡng; SCL thêm L − 1 phép so cuối).
    Tính chất: tổng theo loại phép của cổng 12 thống kê = số phép của một cài đặt thẳng, với mọi (N, K)."""
    for N, K in ((1024, 512), (512, 256), (1024, 768), (256, 100), (64, 17)):
        it = cu.gate_items("L12", N, K)
        by = {k: sum(c for _, kk, c, _ in it if kk == k) for k in cu.KINDS}
        q = K // 2 + 1
        cmp_straight = (K - 1) + 3 * K + cu.topm(K, q) + (N - 1) + 1     # min; ba bộ đếm; chọn K/2+1 nhỏ nhất; min kênh; ngưỡng
        add_straight = (K - 1) + K + (N - 1)                              # tổng lá; cộng dồn K bình phương rồi trừ; tổng kênh
        mac_straight = (K + 3) + 4 + 12                                   # K bình phương, 1/K, bình phương TB, căn; 4 nội suy; 12 tích
        assert (by["cmp"], by["add"], by["mac"]) == (cmp_straight, add_straight, mac_straight)
        assert by["node"] == by["pm"] == by["lut"] == 0
        h = cu.gate_items("H", N, K)
        assert sum(c for _, _, c, _ in h) == K and {k for _, k, _, _ in h} == {"cmp"}
    assert sum(c for _, _, c, _ in cu.gate_items("L12", 1024, 512)) == 8463
    assert sum(c for _, _, c, _ in cu.act_items("D", 1024, 512, 4)) == 2077
    assert sum(c for _, _, c, _ in cu.act_items("R", 1024, 512, 4)) == 15045


def test_c096_cost_conventions_are_the_same_for_every_decoder():
    """C-096 (câu 'SCL-2 đắt hơn 9 %' so hai số KHÁC phạm vi): mọi bộ giải mã dùng CHUNG một quy ước.
    (a) C_f không đổi khi nhân mọi trọng số với một hằng số; (b) C_f tuyến tính tăng theo tỉ lệ kích hoạt a và tăng theo T;
    (c) điểm hoà vốn giải đúng C_f(a*) = đích, và âm ⇔ riêng cổng đã đắt hơn đích; (d) SCL và bộ có cổng dùng cùng hàm
    đếm phép chọn; (e) quy ước nêu rõ: SCL với L = 1 = SC + PM + 2K (K giá trị PM của nhánh bị loại, K phép so) — một bộ
    SCL thật ở L = 1 không cần phần đó, nên KHÔNG dùng số này làm 'chi phí của SC'."""
    rng = np.random.default_rng(96)
    N, K = 1024, 512
    info = construct_ga(N, K, 2.0, 0.5)[0]
    for _ in range(100):
        w = {k: float(10.0 ** rng.uniform(-1, 1)) for k in cu.KINDS}
        c = float(10.0 ** rng.uniform(-2, 2))
        w2 = {k: c * v for k, v in w.items()}
        a, T = float(rng.uniform(0, 1)), int(rng.integers(1, 9))
        for gate, rule in (("L12", "D"), ("L12", "R"), ("H", "D"), ("H", "R")):
            f = cu.gated_cf(gate, rule, N, K, T, a, w)
            assert abs(f - cu.gated_cf(gate, rule, N, K, T, a, w2)) < 1e-9 * f
            f0, f1 = cu.gated_cf(gate, rule, N, K, T, 0.0, w), cu.gated_cf(gate, rule, N, K, T, 1.0, w)
            assert abs(f - (f0 + a * (f1 - f0))) < 1e-9 * f and f1 > f0
            if T < 8:
                assert cu.gated_cf(gate, rule, N, K, T + 1, max(a, 1e-3), w) > cu.gated_cf(gate, rule, N, K, T, max(a, 1e-3), w)
            tgt = cu.scl_cf(N, K, 2, w)
            be = cu.breakeven(gate, rule, N, K, T, tgt, w)
            assert abs(cu.gated_cf(gate, rule, N, K, T, be, w) - tgt) < 1e-9 * tgt and (be < 0) == (f0 > tgt)
        for L in (1, 2, 4, 8):
            assert abs(cu.scl_cf(N, K, L, w) - cu.scl_cf(N, K, L, w2)) < 1e-9 * cu.scl_cf(N, K, L, w)
            assert cu.scl_cf(N, K, L, w, info, late=True) <= cu.scl_cf(N, K, L, w) + 1e-12
    S = cu.S_of(N)
    it = {k: c for _, k, c, _ in cu.scl_items(N, K, 1)}
    assert (it["node"], it["pm"], it["cmp"]) == (S, N + K, 0)                         # 'cmp' cuối: L − 1 = 0 ghi đè mục chọn
    assert sum(c for _, _, c, _ in cu.scl_items(N, K, 1)) == (S + N) + 2 * K           # SC + PM, cộng 2K
    for L in (1, 2, 4, 8):                                                            # số cập nhật PM khớp bộ đếm của scl.py
        an = SCLDecoder.analytic_ops(N, L, K)
        sc = {n: c for n, _, c, _ in cu.scl_items(N, K, L)}
        assert sc["SCL: node operations"] == an["f_per_frame"] + an["g_per_frame"]
        assert sc["SCL: path-metric updates"] == an["pm_updates_per_frame"]
        assert sc["SCL: keep L of 2L paths at every information bit"] == an["sorts_per_frame"] * cu.select_cmp(an["sort_width"], L)
        assert sc["SCL: final choice of the smallest path metric"] == L - 1


def test_c104_node_operations_before_a_leaf_follow_the_sc_schedule():
    """C-104 (SCL 'bắt đầu muộn'): ops_until_leaf(N, i) = số phép nút mà lịch SC thực hiện tới khi có LLR của lá i;
    tổng tới lá cuối = N·log2 N."""
    def schedule(N):
        out, cnt = [], [0]

        def rec(size):
            if size == 1:
                out.append(cnt[0]); return
            cnt[0] += size // 2; rec(size // 2); cnt[0] += size // 2; rec(size // 2)

        rec(N)
        return out

    for n in range(1, 9):
        N = 2 ** n
        sch = schedule(N)
        assert [cu.ops_until_leaf(N, i) for i in range(N)] == sch and sch[-1] == cu.S_of(N) - 0 * N
        assert cu.ops_until_leaf(N, N - 1) == N * n


# --------------------------------------------------------------------------- thống kê của EXP-024 (Holm, trộn theo thời gian)
def test_holm_and_time_sharing_mixture_properties():
    """PT (6)–(7) của bản thảo: θ ∈ [0, 1], chi phí kỳ vọng của hỗn hợp BẰNG đúng chi phí của A, FER của hỗn hợp tuyến tính
    theo θ, ngoài miền thì trả None. Holm: p hiệu chỉnh ≥ p gốc, ≤ 1, giữ thứ tự, và nhỏ nhất = m·p_min."""
    import review_checks as rc
    rng = np.random.default_rng(67)
    for _ in range(200):
        m = int(rng.integers(1, 9))
        ps = list(rng.random(m) * 10.0 ** rng.integers(-6, 1))
        adj = rc.holm(ps)
        assert all(a >= p - 1e-15 and a <= 1.0 for a, p in zip(adj, ps))
        o = np.argsort(ps)
        assert all(adj[o[i]] <= adj[o[i + 1]] + 1e-15 for i in range(m - 1))
        assert abs(adj[o[0]] - min(1.0, m * ps[o[0]])) < 1e-15
    n = 5000
    for _ in range(100):
        WB = rng.random((n, 8)) < np.linspace(0.3, 0.1, 8)
        wa = rng.random(n) < 0.15
        cost_b = list(np.cumsum(rng.uniform(0.1, 0.5, 8)) + 1.0)
        cost_a = float(rng.uniform(cost_b[0] - 0.2, cost_b[-1] + 0.2))
        r = rc.mixture(wa, WB, cost_a, cost_b)
        if cost_a < cost_b[0] or cost_a > cost_b[-1]:
            assert r is None
            continue
        th, Tl, Th = r["theta"], r["T_low"], r["T_high"]
        assert 0.0 <= th <= 1.0 and cost_b[Tl - 1] <= cost_a + 1e-12
        assert abs((1 - th) * cost_b[Tl - 1] + th * cost_b[Th - 1] - cost_a) < 1e-9 or Tl == 8
        assert abs(r["fer_mix"] - ((1 - th) * WB[:, Tl - 1].mean() + th * WB[:, Th - 1].mean())) < 1e-12
        assert abs(r["risk_diff"] - (wa.mean() - r["fer_mix"])) < 1e-12 and 0.0 <= r["p"] <= 1.0


def test_two_mcnemar_implementations_agree():
    """review_checks.mcn và polarlib.stats.mcnemar_exact là HAI lối gọi của cùng một phép kiểm định: phải cho cùng p."""
    import review_checks as rc
    rng = np.random.default_rng(31)
    for _ in range(100):
        wa, wb = rng.random(3000) < 0.05, rng.random(3000) < 0.06
        r = rc.mcn(wa, wb)
        n01, n10 = int((~wa & wb).sum()), int((wa & ~wb).sum())
        assert (r["a_only_wrong"], r["b_only_wrong"]) == (n10, n01)
        assert r["p"] == mcnemar_exact(PairedBinaryCounts(3000 - n01 - n10 - int((wa & wb).sum()), n01, n10, int((wa & wb).sum())))


# --------------------------------------------------------------------------- bất biến NGẦM của luồng khung thử
def test_frame_stream_depends_on_the_batch_partition():
    """[PVD] Bất biến ngầm: 'khung thứ i của luồng [hạt giống, N, idx]' CHỈ được định nghĩa khi mọi script sinh theo lô 1000
    (bit của cả lô rồi nhiễu của cả lô). Đổi cỡ lô thì các khung sau lô đầu KHÁC đi — phản ví dụ giữ ở đây. Mọi phép so
    'trên cùng khung' của P01 dựa vào quy ước lô 1000 và số khung là bội của 1000."""
    N, K = 64, 32
    info = construct_ga(N, K, 2.0, 0.5)[0]

    def gen(batch, total):
        rng = np.random.default_rng([91001, N, 1]); out = []; done = 0
        while done < total:
            B = min(batch, total - done)
            bits = rng.integers(0, 2, (B, K), dtype=np.uint8)
            out.append(awgn_llr(encode(bits, info, N), ebn0_to_sigma(2.0, 0.5), rng)[0]); done += B
        return np.concatenate(out)

    a, b, c = gen(1000, 2000), gen(500, 2000), gen(1000, 1500)
    assert np.array_equal(a, gen(1000, 2000))                    # cùng lô ⇒ trùng từng bit
    assert not np.array_equal(a[:500], b[:500]) or not np.array_equal(a[500:1000], b[500:1000])
    assert not np.array_equal(a, b)
    assert np.array_equal(a[:1000], c[:1000]) and not np.array_equal(a[1000:1500], c[1000:1500])


# --------------------------------------------------------------------------- kiểm trên TỆP KẾT QUẢ đã lưu (bỏ qua nếu chưa có tệp)
RC = ROOT / "results" / "review_checks"


def test_stored_variants_obey_the_budget_and_monotonicity_invariants():
    """Lỗi mẫu số ('harm_per_frame' tính trên TỔNG số khung) và INV-12, INV-13, INV-14 trên số liệu thật của (1024, 512):
    fe = tổng sáu loại; fer = fe/khung; sàn không đổi theo T và theo luật; rank không tăng, pm và harm không giảm theo T;
    trong dữ liệu này FER không tăng theo T (điều này KHÔNG phải định lý — xem INV-14)."""
    if not (RC / "variants_20261201.csv").is_file():
        print("BỎ QUA: chưa có tệp kết quả EXP-024 (results/review_checks/variants_20261201.csv)")
        return
    with open(RC / "variants_20261201.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    G, F = {}, {}
    for r in rows:
        c = {k: int(r[k]) for k in ("fe", "err_miss", "err_multi", "err_ml0", "err_rank", "err_pm", "err_harm", "floor", "frames")}
        assert c["fe"] == sum(c[k] for k in ("err_miss", "err_multi", "err_ml0", "err_rank", "err_pm", "err_harm"))
        assert c["floor"] == c["err_miss"] + c["err_multi"] + c["err_ml0"] <= c["fe"]
        assert abs(float(r["fer"]) - c["fe"] / c["frames"]) < 1e-12
        G.setdefault((r["snr"], r["gate"], r["rule"]), {})[int(r["T"])] = c
        F.setdefault((r["snr"], r["gate"]), set()).add(c["floor"])
    assert len(rows) == 960 and all(len(v) == 1 for v in F.values())
    for d in G.values():
        for T in range(1, 8):
            x, y = d[T], d[T + 1]
            assert y["err_rank"] <= x["err_rank"] and y["err_pm"] >= x["err_pm"] and y["err_harm"] >= x["err_harm"] and y["fe"] <= x["fe"]


def test_checksum_list_resolves_from_one_base_directory():
    """Lỗi 01/12 (danh sách mã băm trộn hai thư mục gốc): mọi dòng phải mở được từ research/ và khớp mã băm."""
    if not (RC / "SHA256SUMS_20261201.txt").is_file():
        print("BỎ QUA: chưa có tệp kết quả EXP-024 (results/review_checks/SHA256SUMS_20261201.txt)")
        return
    n = 0
    for line in (RC / "SHA256SUMS_20261201.txt").read_text(encoding="utf-8").splitlines():
        h, rel = line.split("  ", 1)
        f = ROOT / rel
        assert f.is_file(), rel
        assert hashlib.sha256(f.read_bytes()).hexdigest() == h, rel
        n += 1
    assert n >= 41


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

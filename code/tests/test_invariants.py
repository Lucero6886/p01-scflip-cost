"""Bất biến của hệ thống P01 — phép thử TÍNH CHẤT (C-105, 02/12/2026).

Mỗi phép thử nêu MỘT bất biến mà mã hoặc bản thảo dựa vào, cùng một trong ba trạng thái:
  [CM]  có chứng minh (viết ở docs/thesis/bat-bien-va-gioi-han.md) + thử ngẫu nhiên/vét cạn ở đây;
  [ĐO]  chỉ kiểm bằng số (không có chứng minh tổng quát), nêu rõ miền đã thử;
  [PVD] bất biến KHÔNG đúng ngoài một miền — phép thử giữ một phản ví dụ cụ thể để ranh giới không bị quên.
Không dùng thư viện ngoài: sinh ngẫu nhiên có hạt giống (tái lập được), vét cạn trên mã ngắn (N = 8, 16).

Chạy (không cần pytest; nút KIEM-TRA tự chạy tệp này):  cd research/code && python tests/test_invariants.py
"""
from __future__ import annotations

import itertools
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]            # .../research
for p in (ROOT / "code", ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from polarlib import awgn_llr, construct_ga, ebn0_to_sigma, encode  # noqa: E402
from polarlib.construction import ga_means  # noqa: E402
from polarlib.encode import polar_transform  # noqa: E402
from polarlib.features import (build_candidates_and_features_v2, build_candidates_v2,  # noqa: E402
                               build_features_v2, label_in_candidates)
from polarlib.flip_metrics import dscf_metric, dscf_order, minllr_order, sequence_path_metric  # noqa: E402
from polarlib.sc import SCDecoder, f_exact, f_minsum  # noqa: E402
from polarlib.stats import PairedBinaryCounts, mcnemar_exact, paired_risk_difference_ci  # noqa: E402


# --------------------------------------------------------------------------- công cụ dùng chung
def boxplus_ref(a, b):
    """boxplus viết theo log-sum-exp: ln(1 + e^{a+b}) − ln(e^a + e^b) (float64, ổn định số); độc lập với f_exact,
    và bằng 2·atanh(tanh(a/2)·tanh(b/2)) (kiểm ở INV-01 trong miền tanh chưa bão hoà)."""
    return np.logaddexp(0.0, a + b) - np.logaddexp(a, b)


def forced_llr(L, u):
    """LLR quyết định λ_i dọc theo quỹ đạo ÉP u (u tuỳ ý, kể cả vi phạm bit đóng băng); float64; cài đặt độc lập với sc.py."""
    L = np.asarray(L, dtype=np.float64)
    lam = np.zeros(L.size)
    pos = [0]

    def rec(l):
        if l.size == 1:
            i = pos[0]
            lam[i] = l[0]
            pos[0] += 1
            return np.array([u[i]], dtype=np.uint8)
        h = l.size // 2
        a, b = l[:h], l[h:]
        x1 = rec(boxplus_ref(a, b))
        x2 = rec(b + (1.0 - 2.0 * x1) * a)
        return np.concatenate([x1 ^ x2, x2])

    rec(L)
    return lam


def softplus(t):
    return np.maximum(t, 0.0) + np.log1p(np.exp(-np.abs(t)))


def channel_nll(llr, u):
    """−ln P(u | y) với tiên nghiệm đều trên {0,1}^N:  Σ_j ln(1 + exp(−s_j L_j)),  s = 1 − 2·x(u)."""
    x = polar_transform(np.atleast_2d(u).astype(np.uint8))
    return softplus(-(1.0 - 2.0 * x) * np.atleast_2d(llr).astype(np.float64)).sum(axis=1)


def random_mask(rng, N, K):
    info = np.sort(rng.choice(N, K, replace=False))
    frozen = np.ones(N, dtype=bool)
    frozen[info] = False
    return info, frozen


class Tiny:
    """mã ngắn + MỌI lượt lật đơn của mỗi khung (vét cạn theo vị trí lật)."""

    def __init__(self, N=16, K=8, snr=1.0, frames=1500, seed=0, mask="ga", mode="exact"):
        rng = np.random.default_rng([20261202, N, K, seed])
        if mask == "ga":
            self.info, self.frozen, _ = construct_ga(N, K, 2.0, K / N)
        else:
            self.info, self.frozen = random_mask(rng, N, K)
        self.N, self.K, self.F = N, K, frames
        bits = rng.integers(0, 2, (frames, K), dtype=np.uint8)
        self.u = np.zeros((frames, N), dtype=np.uint8)
        self.u[:, self.info] = bits
        llr, _ = awgn_llr(encode(bits, self.info, N), ebn0_to_sigma(snr, K / N), rng)
        self.llr = llr.astype(np.float64)
        dec = SCDecoder(N, self.frozen, mode=mode)
        big = np.repeat(self.llr, K + 1, axis=0)
        flips = np.tile(np.concatenate([[-1], self.info]), frames)
        U, D = dec.decode(big, flips)
        self.U = U.reshape(frames, K + 1, N)                     # [:, 0] = lượt gốc; [:, 1 + r] = lật bit thông tin thứ r
        self.PM = sequence_path_metric(U, D).reshape(frames, K + 1)
        self.MC = channel_nll(big, U).reshape(frames, K + 1)     # metric kênh float64 của từng ứng viên
        self.MT = channel_nll(self.llr, self.u)                  # metric kênh của từ ĐÃ PHÁT
        self.OK = np.all(self.U == self.u[:, None, :], axis=2)
        self.wrong0 = ~self.OK[:, 0]
        diff = self.U[:, 0][:, self.info] != bits
        self.i1 = np.where(self.wrong0, np.argmax(diff, axis=1), -1)   # hạng (trong tập thông tin) của bit lỗi đầu
        rows = np.arange(frames)
        self.genie = self.wrong0 & self.OK[rows, 1 + np.maximum(self.i1, 0)]
        self.ml0 = self.wrong0 & self.genie & (self.MC[:, 0] <= self.MT)

    def decide(self, order, T, gate=None):
        """order: (F, ≥T) hạng thông tin theo thứ tự thử. Trả (sai (F,), lớp lỗi (F,) trong
        {'', 'miss', 'multi', 'ml0', 'rank', 'pm', 'harm'}). Hoà: phần tử SỚM nhất của danh sách (np.argmin)."""
        F = self.F
        gate = np.ones(F, dtype=bool) if gate is None else gate
        lst = np.concatenate([np.zeros((F, 1), dtype=np.int64), 1 + order[:, :T]], axis=1)
        mc = np.take_along_axis(self.MC, lst, axis=1)
        sel = np.take_along_axis(lst, np.argmin(mc, axis=1)[:, None], axis=1)[:, 0]
        sel = np.where(gate, sel, 0)
        wrong = ~self.OK[np.arange(F), sel]
        in_list = (order[:, :T] == self.i1[:, None]).any(axis=1) & self.wrong0
        cls = np.full(F, "", dtype=object)
        cls[self.wrong0 & ~gate] = "miss"
        cls[self.wrong0 & gate & ~self.genie] = "multi"
        cls[self.wrong0 & gate & self.genie & self.ml0] = "ml0"
        rest = self.wrong0 & gate & self.genie & ~self.ml0
        cls[rest & ~in_list] = "rank"
        cls[rest & in_list & wrong] = "pm"
        cls[~self.wrong0 & wrong] = "harm"
        return wrong, cls

    def floor(self, gate=None):
        gate = np.ones(self.F, dtype=bool) if gate is None else gate
        return self.wrong0 & (~gate | ~self.genie | self.ml0)


_TINY = {}


def tiny(**kw):
    key = tuple(sorted(kw.items()))
    if key not in _TINY:
        _TINY[key] = Tiny(**kw)
    return _TINY[key]


# =========================================================================== A. nhân f, g, mã hoá, SC
def test_inv01_f_exact_is_boxplus_and_symmetric():
    """[CM] INV-01: f_exact(a,b) = 2·atanh(tanh(a/2)·tanh(b/2)); giao hoán và LẺ theo từng biến ĐÚNG TỪNG BIT (float32/64);
    |f| ≤ min(|a|,|b|) ≤ |f_minsum|."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 4, 200000), rng.normal(0, 4, 200000)
    assert np.max(np.abs(f_exact(a, b) - boxplus_ref(a, b))) < 1e-12
    sm = (np.abs(a) < 8) & (np.abs(b) < 8)
    assert np.max(np.abs(f_exact(a, b) - 2.0 * np.arctanh(np.tanh(a / 2.0) * np.tanh(b / 2.0)))[sm]) < 1e-9
    assert np.all(np.abs(f_exact(a, b)) <= np.minimum(np.abs(a), np.abs(b)) + 1e-12)
    assert np.array_equal(np.abs(f_minsum(a, b)), np.minimum(np.abs(a), np.abs(b)))
    for dt in (np.float32, np.float64):
        x, y = a.astype(dt), b.astype(dt)
        assert np.array_equal(f_exact(x, y), f_exact(y, x))
        assert np.array_equal(f_exact(-x, y), -f_exact(x, y))
        assert np.array_equal(f_exact(x, -y), -f_exact(x, y))


def test_inv02_float32_error_of_f_is_absolute_so_its_sign_can_flip_near_zero():
    """[ĐO]+[PVD] INV-02: sai số của f_exact là TUYỆT ĐỐI (hai số hạng khử nhau khi một đầu vào nhỏ): ở float32
    |f32 − f64| ≤ 5e-7·(1 + |f|). Hệ quả: 'dấu của f = tích hai dấu' KHÔNG đúng tuyệt đối — phản ví dụ được giữ ở đây — nhưng
    chỉ khi |f| thật < 5e-7 (float32) hoặc < 1e-14 (float64), tức quyết định đó vốn là tung đồng xu."""
    rng = np.random.default_rng(2)
    n = 2_000_000
    a = (rng.uniform(-1, 1, n) * 10.0 ** rng.uniform(-9, 1.3, n)).astype(np.float32)
    b = (rng.uniform(-1, 1, n) * 10.0 ** rng.uniform(-3, 1.3, n)).astype(np.float32)
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    f, f64, ref = f_exact(a, b), f_exact(a64, b64), boxplus_ref(a64, b64)
    assert np.max(np.abs(f - f64) / (1.0 + np.abs(f64))) < 5e-7
    nz = (a != 0) & (b != 0)
    truth = np.sign(a64) * np.sign(b64)
    bad32 = (np.sign(f) != truth) & nz & (f != 0)
    assert bad32.any(), "không còn phản ví dụ: cập nhật ghi chú INV-02"
    assert np.abs(ref[bad32]).max() < 5e-7
    bad64 = (np.sign(f64) != truth) & nz & (f64 != 0)
    assert not bad64.any() or np.abs(ref[bad64]).max() < 1e-14


def test_inv03_transform_is_linear_involution_and_commutes_with_bit_reversal():
    """[CM] INV-03 (D-001: chỉ số tự nhiên, không B_N): x = u·F^{⊗n} tuyến tính, tự nghịch đảo, và B·F^{⊗n} = F^{⊗n}·B."""
    rng = np.random.default_rng(3)
    for n in range(1, 9):
        N = 2 ** n
        u, v = rng.integers(0, 2, (64, N), dtype=np.uint8), rng.integers(0, 2, (64, N), dtype=np.uint8)
        assert np.array_equal(polar_transform(polar_transform(u)), u)
        assert np.array_equal(polar_transform(u ^ v), polar_transform(u) ^ polar_transform(v))
        br = np.array([int(format(i, f"0{n}b")[::-1], 2) for i in range(N)])
        assert np.array_equal(polar_transform(u[:, br]), polar_transform(u)[:, br])


def test_inv04_sc_noiseless_roundtrip_for_any_frozen_set():
    """[CM] INV-04: không nhiễu thì SC trả đúng u với MỌI tập đóng băng (không chỉ tập GA)."""
    rng = np.random.default_rng(4)
    for _ in range(60):
        n = int(rng.integers(1, 8)); N = 2 ** n; K = int(rng.integers(1, N + 1))
        info, frozen = random_mask(rng, N, K)
        bits = rng.integers(0, 2, (8, K), dtype=np.uint8)
        llr = (4.0 * (1.0 - 2.0 * encode(bits, info, N))).astype(np.float32)
        u, _ = SCDecoder(N, frozen).decode(llr)
        assert np.array_equal(u[:, info], bits) and not u[:, frozen].any()


def test_inv05_sc_is_codeword_symmetric_bit_exact():
    """[CM] INV-05: đổi từ mã phát x(u) ⇔ nhân LLR kênh với (1 − 2x): quyết định đổi đúng u, |LLR quyết định| KHÔNG đổi,
    đúng từng bit ở float32. Hệ quả: mọi đặc trưng chỉ dùng |LLR| (cổng, bộ xếp hạng, metric DSCF) bất biến với từ mã."""
    rng = np.random.default_rng(5)
    for N, K in ((16, 8), (64, 32), (256, 128)):
        info, frozen, _ = construct_ga(N, K, 2.0, K / N)
        bits = rng.integers(0, 2, (300, K), dtype=np.uint8)
        x = encode(bits, info, N)
        llr0, _ = awgn_llr(np.zeros_like(x), ebn0_to_sigma(1.5, K / N), rng)
        llr1 = ((1.0 - 2.0 * x) * llr0).astype(np.float32)
        dec = SCDecoder(N, frozen)
        u0, d0 = dec.decode(llr0)
        u1, d1 = dec.decode(llr1)
        utx = np.zeros((300, N), dtype=np.uint8); utx[:, info] = bits
        assert np.array_equal(u1, u0 ^ utx)
        assert np.array_equal(np.abs(d1), np.abs(d0))
        assert np.array_equal(d1, (1.0 - 2.0 * utx) * d0)


def test_inv06_flip_changes_exactly_one_decision_and_nothing_before_it():
    """[CM] INV-06: lật tại bit thông tin i: quyết định và LLR tại mọi j < i trùng lượt gốc (từng bit), bit i đảo;
    lật tại bit ĐÓNG BĂNG không làm gì (ràng buộc ngầm: người gọi chỉ được truyền vị trí thông tin)."""
    rng = np.random.default_rng(6)
    N, K = 64, 32
    info, frozen = random_mask(rng, N, K)
    llr = rng.normal(0, 3, (400, N)).astype(np.float32)
    dec = SCDecoder(N, frozen)
    u0, d0 = dec.decode(llr)
    pos = rng.choice(info, 400)
    u1, d1 = dec.decode(llr, pos)
    for r in range(400):
        i = pos[r]
        assert np.array_equal(u1[r, :i], u0[r, :i]) and np.array_equal(d1[r, :i + 1], d0[r, :i + 1])
        assert u1[r, i] == 1 - u0[r, i]
    fz = rng.choice(np.where(frozen)[0], 400)
    u2, d2 = dec.decode(llr, fz)
    assert np.array_equal(u2, u0) and np.array_equal(d2, d0)


def test_inv07_ops_counters_scale_with_batch():
    """[CM] INV-07 (lỗi C-001: bộ đếm quên nhân kích thước lô): số phép f, g MỖI KHUNG = (N/2)·log2 N với mọi cỡ lô."""
    rng = np.random.default_rng(7)
    for N in (8, 64, 256):
        frozen = random_mask(rng, N, N // 2)[1]
        for B in (1, 3, 17, 100):
            dec = SCDecoder(N, frozen)
            dec.decode(rng.normal(0, 2, (B, N)).astype(np.float32))
            an = SCDecoder.analytic_ops(N)
            assert dec.ops["f"] == B * an["f_per_frame"] and dec.ops["g"] == B * an["g_per_frame"] and dec.ops["frames"] == B
            assert an["total_node_ops"] == N * int(math.log2(N))


# =========================================================================== B. path metric
def test_inv08_path_metric_identity_any_sequence_any_frozen_set():
    """[CM] INV-08 (PT (2) của bản thảo): với boxplus CHÍNH XÁC, tổng trên CẢ N vị trí
        PM(u) = Σ_i ln(1 + exp(−(1−2u_i)·λ_i)) = −ln P(u|y) = c(y) − ½·Σ_j L_j·s_j(x(u)),  c(y) = Σ_j ln(2cosh(L_j/2)),
    đúng với MỌI dãy u ∈ {0,1}^N (kể cả không phải từ mã) và mọi véc-tơ LLR."""
    rng = np.random.default_rng(8)
    worst = 0.0
    for _ in range(400):
        N = 2 ** int(rng.integers(1, 7))
        L = rng.normal(0, 3, N)
        u = rng.integers(0, 2, N).astype(np.uint8)
        lam = forced_llr(L, u)
        pm = softplus(-(1.0 - 2.0 * u) * lam).sum()
        s = 1.0 - 2.0 * polar_transform(u[None, :])[0]
        rhs = np.log(2.0 * np.cosh(L / 2.0)).sum() - 0.5 * (L * s).sum()
        assert abs(pm - channel_nll(L, u)[0]) < 1e-8 * (1 + abs(pm)) and abs(pm - rhs) < 1e-8 * (1 + abs(pm))
        worst = max(worst, abs(pm - rhs))
    assert worst < 1e-8


def test_inv09_decoder_path_metric_matches_channel_metric_in_float32():
    """[ĐO] INV-09: với sc.py (float32) và sequence_path_metric, hiệu PM giữa các ứng viên của một khung lệch hiệu metric kênh
    không quá 2e-3 tại N ≤ 256 (bản 1024 đo trong EXP-021/024: 1e-5 … 3e-4)."""
    rng = np.random.default_rng(9)
    for N, K in ((16, 8), (64, 32), (256, 128)):
        info, frozen, _ = construct_ga(N, K, 2.0, K / N)
        bits = rng.integers(0, 2, (200, K), dtype=np.uint8)
        llr, _ = awgn_llr(encode(bits, info, N), ebn0_to_sigma(1.5, K / N), rng)
        dec = SCDecoder(N, frozen)
        u0, d0 = dec.decode(llr)
        u1, d1 = dec.decode(llr, rng.choice(info, 200))
        dpm = sequence_path_metric(u1, d1) - sequence_path_metric(u0, d0)
        dmc = channel_nll(llr, u1) - channel_nll(llr, u0)
        assert np.max(np.abs(dpm - dmc)) < 2e-3


def test_inv10_min_pm_is_ml_on_the_list_exact_but_not_minsum_nor_info_only():
    """[CM]+[PVD] INV-10: chọn PM nhỏ nhất = ML trên danh sách khi (a) boxplus chính xác VÀ (b) PM cộng cả vị trí đóng băng.
    Bỏ một trong hai điều kiện thì có phản ví dụ (giữ ở đây)."""
    t = tiny(N=16, K=8, snr=1.0, frames=1500, seed=0)
    assert np.mean(np.argmin(t.PM, axis=1) == np.argmin(t.MC, axis=1)) == 1.0
    assert np.max(np.abs((t.PM - t.PM[:, :1]) - (t.MC - t.MC[:, :1]))) < 1e-4
    tm = tiny(N=16, K=8, snr=1.0, frames=1500, seed=0, mode="minsum")           # (a) sai: min-sum
    assert np.any(np.argmin(tm.PM, axis=1) != np.argmin(tm.MC, axis=1))
    dec = SCDecoder(t.N, t.frozen)                                               # (b) sai: chỉ cộng vị trí thông tin
    big = np.repeat(t.llr, t.K + 1, axis=0)
    U, D = dec.decode(big, np.tile(np.concatenate([[-1], t.info]), t.F))
    tt = (1.0 - 2.0 * U[:, t.info].astype(np.float64)) * D[:, t.info].astype(np.float64)
    pm_info = softplus(-tt).sum(axis=1).reshape(t.F, t.K + 1)
    assert np.any(np.argmin(pm_info, axis=1) != np.argmin(t.MC, axis=1))


# =========================================================================== C. giới hạn của lật đơn
def test_inv11_only_the_first_error_position_can_repair_the_frame():
    """[CM] INV-11: lật đơn tại i cho ra đúng từ đã phát ⇒ i là bit lỗi ĐẦU của lượt gốc; lượt gốc đúng ⇒ mọi lượt lật đều sai."""
    for kw in (dict(N=8, K=4, frames=3000, seed=1), dict(N=16, K=8, frames=1500, seed=0), dict(N=16, K=11, frames=1500, seed=2, mask="random"),
               dict(N=32, K=16, frames=800, seed=3)):
        t = tiny(snr=1.0, **kw)
        ok = t.OK[:, 1:]
        assert not ok[~t.wrong0].any()
        f, r = np.nonzero(ok)
        assert np.array_equal(r, t.i1[f])
        assert t.wrong0.sum() > 50 and t.genie.sum() > 20


def test_inv12_floor_is_a_lower_bound_for_every_single_flip_rule_and_is_attained():
    """[CM] INV-12 ('sàn bất biến theo luật'): với MỌI luật chọn vị trí (ở đây: hoán vị ngẫu nhiên, mọi T từ 0 đến K, mọi cổng),
    khung thuộc miss ∪ multi ∪ ML0 luôn ra sai; luật 'thần' (chỉ lật bit lỗi đầu) ĐẠT đúng sàn."""
    for kw in (dict(N=16, K=8, frames=1500, seed=0), dict(N=32, K=16, frames=800, seed=3), dict(N=16, K=11, frames=1500, seed=2, mask="random")):
        t = tiny(snr=1.0, **kw)
        rng = np.random.default_rng(12)
        for _ in range(30):
            order = np.argsort(rng.random((t.F, t.K)), axis=1)
            T = int(rng.integers(0, t.K + 1))
            gate = rng.random(t.F) < rng.uniform(0.2, 1.0)
            wrong, _ = t.decide(order, T, gate)
            assert np.all(wrong[t.floor(gate)])
        genie_order = np.where(t.i1[:, None] >= 0, t.i1[:, None], 0)
        gate = t.wrong0.copy()                                   # cổng lý tưởng: chỉ mở ở khung lượt gốc sai
        wrong, cls = t.decide(genie_order, 1, gate)
        assert np.array_equal(wrong, t.floor(gate)) and not np.isin(cls, ["rank", "pm", "harm"]).any()


def test_inv13_six_classes_partition_the_errors():
    """[CM] INV-13: sáu loại lỗi loại trừ nhau và phủ hết (định nghĩa TUẦN TỰ + quy tắc hoà 'phần tử sớm nhất')."""
    t = tiny(N=16, K=8, snr=1.0, frames=1500, seed=0)
    rng = np.random.default_rng(13)
    for _ in range(40):
        order = np.argsort(rng.random((t.F, t.K)), axis=1)
        gate = rng.random(t.F) < 0.7
        wrong, cls = t.decide(order, int(rng.integers(0, t.K + 1)), gate)
        assert np.array_equal(wrong, cls != "")
        assert np.array_equal(cls[t.floor(gate)] != "", np.ones(int(t.floor(gate).sum()), dtype=bool))


def test_inv14_nested_lists_rank_shrinks_pm_and_harm_grow_but_fer_is_not_monotone():
    """[CM]+[PVD] INV-14: với danh sách LỒNG nhau (T tăng): tập 'rank' không tăng, tập 'pm' và 'harm' không giảm.
    Vì thế 'thêm lượt thử không bao giờ hại' SAI ở mức từng khung, và có thể sai cả ở mức tổng (phản ví dụ giữ ở đây)."""
    t = tiny(N=16, K=8, snr=1.0, frames=1500, seed=0)
    dec = SCDecoder(t.N, t.frozen)
    _, d0 = dec.decode(t.llr)
    order = dscf_order(np.abs(d0[:, t.info]), 0.3)
    prev = None
    lost = 0
    for T in range(0, t.K + 1):
        wrong, cls = t.decide(order, T)
        if prev is not None:
            pw, pc = prev
            assert np.all((cls == "rank") <= (pc == "rank"))
            assert np.all((pc == "pm") <= (cls == "pm")) and np.all((pc == "harm") <= (cls == "harm"))
            lost += int(np.sum(~pw & wrong))
        prev = (wrong, cls)
    assert lost > 0                                              # có khung ĐÚNG ở T mà SAI ở T + 1
    found = False                                                # mức tổng: tồn tại tập khung mà FER(T + 1) > FER(T)
    for seed in range(40):
        s = tiny(N=8, K=4, snr=3.0, frames=300, seed=seed)
        _, dd = SCDecoder(s.N, s.frozen).decode(s.llr)
        o = dscf_order(np.abs(dd[:, s.info]), 0.3)
        fe = [int(s.decide(o, T)[0].sum()) for T in range(0, s.K + 1)]
        if any(y > x for x, y in zip(fe, fe[1:])):
            found = True
            break
    assert found


def test_inv15_selected_wrong_word_is_at_least_as_likely_as_the_truth():
    """[CM] INV-15: lỗi loại 'pm' và 'harm' (và ML0) là lỗi kiểu ML: từ được chọn là TỪ MÃ có xác suất ≥ từ đã phát,
    nên bộ giải mã ML đầy đủ cũng sai hoặc hoà. Kiểm bằng vét cạn 2^K từ mã."""
    t = tiny(N=16, K=8, snr=1.0, frames=1500, seed=0)
    book = np.zeros((2 ** t.K, t.N), dtype=np.uint8)
    book[:, t.info] = np.array(list(itertools.product((0, 1), repeat=t.K)), dtype=np.uint8)
    xs = 1.0 - 2.0 * polar_transform(book)
    ml = softplus(-(xs[None, :, :] * t.llr[:, None, :])).sum(axis=2).min(axis=1)       # metric của từ mã ML
    rng = np.random.default_rng(15)
    n_pm = 0
    for _ in range(10):
        order = np.argsort(rng.random((t.F, t.K)), axis=1)
        wrong, cls = t.decide(order, int(rng.integers(1, t.K + 1)))
        m = np.isin(cls, ["pm", "harm", "ml0"])
        n_pm += int(m.sum())
        assert np.all(ml[m] <= t.MT[m] + 1e-12)
    assert n_pm > 20
    assert not t.U[:, :, t.frozen].any()                         # mọi ứng viên đều là từ mã (bit đóng băng = 0)


# =========================================================================== D. metric lật và tập ứng viên
def test_inv16_dscf_at_alpha_one_is_the_first_error_posterior():
    """[CM] INV-16: M_1(i) = −ln[ p_i · Π_{j<i}(1 − p_j) ] với p_j = 1/(1 + e^{|Λ_j|}): tại α = 1 metric DSCF là
    −log xác suất 'i là bit lỗi đầu' NẾU |Λ| là độ tin cậy thật; α ≠ 1 bù cho việc |Λ| bị lệch."""
    rng = np.random.default_rng(16)
    a = np.abs(rng.normal(0, 3, (200, 40)))
    p = 1.0 / (1.0 + np.exp(a))
    logq = np.log(p) + np.concatenate([np.zeros((200, 1)), np.cumsum(np.log1p(-p), axis=1)[:, :-1]], axis=1)
    assert np.max(np.abs(dscf_metric(a, 1.0) + logq)) < 1e-9


def test_inv17_dscf_limits_minllr_and_index_order():
    """[CM] INV-17: α → ∞ cho thứ tự |Λ| tăng dần; α → 0+ cho thứ tự CHỈ SỐ (bit sớm nhất trước)."""
    rng = np.random.default_rng(17)
    a = np.abs(rng.normal(0, 3, (300, 64))) + 1e-3
    assert np.array_equal(dscf_order(a, 1e4), minllr_order(a))
    assert np.array_equal(dscf_order(a, 1e-7), np.broadcast_to(np.arange(64), a.shape))


def test_inv18_dscf_must_be_accumulated_in_decoding_order():
    """[CM] INV-18 (lỗi C-009): số hạng tổng của M_α tại i chỉ phụ thuộc các vị trí ≤ i theo THỨ TỰ GIẢI MÃ. Nếu tính trên danh
    sách đã sắp theo |Λ| thì M_α đơn điệu và suy biến về min-|Λ| — đúng lỗi đã từng mắc."""
    rng = np.random.default_rng(18)
    a = np.abs(rng.normal(0, 3, (200, 50)))
    m = dscf_metric(a, 0.3)
    b = a.copy(); b[:, 30:] = np.abs(rng.normal(0, 3, (200, 20)))
    assert np.array_equal(dscf_metric(b, 0.3)[:, :30], m[:, :30])
    s = np.sort(a, axis=1)
    assert np.array_equal(dscf_order(s, 0.3), np.broadcast_to(np.arange(50), s.shape))
    assert np.mean(np.all(dscf_order(a, 0.3) == minllr_order(a), axis=1)) < 0.05


def test_inv19_candidate_pool_contains_dscf_top_n_only_when_n_le_C():
    """[CM]+[PVD] INV-19 (C-012, bất biến ARCH-3a): tập ứng viên có đúng C phần tử khác nhau, sắp theo |Λ| tăng dần, chứa
    top-(C − n) theo |Λ| và top-n theo DSCF(α của TẬP = 0,3). Điều kiện ngầm n ≤ C: vi phạm thì mất bất biến (phản ví dụ).
    Lưu ý: bất biến nói về DSCF với α = 0,3; top-T của DSCF với α KHÁC không được bảo đảm nằm trong tập."""
    rng = np.random.default_rng(19)
    for _ in range(60):
        Kt = int(rng.integers(8, 200)); C = int(rng.integers(2, 40)); n = int(rng.integers(0, C + 1))
        a = np.abs(rng.normal(0, 3, (20, Kt))).astype(np.float32)
        if rng.random() < 0.3:
            a = np.round(a, 1)                                   # có giá trị trùng nhau
        cand = build_candidates_v2(a, C, n, 0.3)
        Ce = min(C, Kt)
        assert cand.shape == (20, Ce)
        srt = np.sort(cand, axis=1)
        assert np.all(srt[:, 1:] != srt[:, :-1])
        ac = np.take_along_axis(a, cand, axis=1)
        assert np.all(ac[:, 1:] >= ac[:, :-1])
        top_ds = dscf_order(a, 0.3)[:, :min(n, Ce)]
        top_ml = minllr_order(a)[:, :max(Ce - n, 0)]
        for r in range(20):
            assert set(top_ds[r]) <= set(cand[r]) and set(top_ml[r]) <= set(cand[r])
    a = np.abs(rng.normal(0, 3, (200, 64))).astype(np.float32)   # phản ví dụ 1: n > C
    cand = build_candidates_v2(a, 4, 8, 0.3)
    top = dscf_order(a, 0.3)[:, :8]
    assert any(not set(top[r]) <= set(cand[r]) for r in range(200))
    cand = build_candidates_v2(a, 32, 8, 0.3)                    # phản ví dụ 2: α của luật khác α của tập
    top7 = dscf_order(a, 0.7)[:, :8]
    assert any(not set(top7[r]) <= set(cand[r]) for r in range(200))


def test_inv20_unified_builder_equals_two_step_builder_and_global_dscf_rank():
    """[CM] INV-20 (lỗi kế toán đã khoá bằng API hợp nhất): một lần tính metric cho đúng cùng ứng viên và đặc trưng như hai
    lời gọi rời; đặc trưng 9 là hạng DSCF TOÀN CỤC (không phải hạng trong tập)."""
    rng = np.random.default_rng(20)
    for _ in range(20):
        Kt = int(rng.integers(40, 300))
        a = np.abs(rng.normal(0, 3, (16, Kt))).astype(np.float32)
        ga = np.abs(rng.normal(5, 2, Kt)) + 0.1
        cand, X = build_candidates_and_features_v2(a, ga, 32, 8, 0.3)
        c2 = build_candidates_v2(a, 32, 8, 0.3)
        assert np.array_equal(cand, c2) and np.array_equal(X, build_features_v2(a, c2, ga, 0.3))
        order = dscf_order(a, 0.3)
        rank = np.empty_like(order); np.put_along_axis(rank, order, np.broadcast_to(np.arange(Kt), order.shape), axis=1)
        assert np.allclose(X[:, :, 9], np.take_along_axis(rank, cand, axis=1) / Kt)


def test_inv21_label_is_minus_one_exactly_when_first_error_is_outside_the_pool():
    """[CM] INV-21: nhãn = vị trí của bit lỗi đầu TRONG tập, −1 nếu ngoài tập (khung đó bị loại khỏi hàm mất mát).
    Ràng buộc ngầm: chỉ gọi cho khung CÓ lỗi (argmax của véc-tơ lỗi toàn 0 trả 0, không phải 'không có')."""
    rng = np.random.default_rng(21)
    a = np.abs(rng.normal(0, 3, (500, 100))).astype(np.float32)
    cand = build_candidates_v2(a, 32, 8, 0.3)
    fe = rng.integers(0, 100, 500)
    y = label_in_candidates(cand, fe)
    for r in range(500):
        if fe[r] in cand[r]:
            assert cand[r, y[r]] == fe[r]
        else:
            assert y[r] == -1
    assert int(np.argmax(np.zeros(5, dtype=bool))) == 0          # cạm bẫy được nêu trong ghi chú


# =========================================================================== E. dựng mã và kênh
def _ga_bounds(N, de, rate):
    """chặn dưới / chặn trên của phép truy hồi GA TÍNH ĐÚNG (số thực), không dùng bước f ở vùng nó hỏng số học:
    f không bao giờ làm tăng trung bình (chặn trên = đầu vào); với m > 100: f(m) ≥ m − 3 (tiệm cận m − 4·ln 2)."""
    from polarlib.construction import _phi, _phi_inv
    sigma2 = 1.0 / (2.0 * rate * 10.0 ** (de / 10.0))
    lo = np.array([2.0 / sigma2])
    hi = lo.copy()

    def fstep(x):
        return _phi_inv(1.0 - (1.0 - _phi(x)) ** 2)

    for _ in range(int(np.log2(N))):
        flo = np.where(lo > 100.0, lo - 3.0, np.minimum(fstep(np.minimum(lo, 100.0)), lo))
        flo = np.where(_phi(lo) >= 1.0, 0.0, flo)
        fhi = np.where((hi > 100.0) | (_phi(hi) >= 1.0), hi, np.minimum(fstep(np.minimum(hi, 100.0)), hi))
        nl, nh = np.empty(2 * lo.size), np.empty(2 * lo.size)
        nl[0::2], nl[1::2], nh[0::2], nh[1::2] = flo, 2 * lo, fhi, 2 * hi
        lo, hi = nl, nh
    return lo, hi


P01_CODES = ((1024, 512, 2.0, "619e873ecbb4"), (512, 256, 2.0, "8df834be8c2f"), (1024, 256, 1.5, "d2135f0dd5ec"),
             (1024, 768, 3.0, "45ba4937b465"), (128, 64, 2.0, "cae650bb2533"))


def test_inv22_frozen_sets_are_certified_and_pinned():
    """[CM, có chứng chỉ số] INV-22: tập đóng băng của năm mã dùng trong P01 (a) không phụ thuộc cách phá hoà (hai phía ranh
    giới khác nhau), (b) TRÙNG tập mà phép truy hồi GA tính đúng sẽ cho — chứng chỉ bằng chặn khoảng: mọi bit thông tin có
    chặn dưới ≥ ranh giới, mọi bit đóng băng có chặn trên ≤ ranh giới —, (c) được GHIM bằng mã băm (các mô hình đóng băng
    và mọi tệp kết quả phụ thuộc đúng các tập này)."""
    import hashlib
    for N, K, de, h in P01_CODES:
        info, frozen, m = construct_ga(N, K, de, K / N)
        s = np.sort(m)
        assert info.size == K and frozen.sum() == N - K and s[N - K] > s[N - K - 1] * (1 + 1e-9)
        lo, hi = _ga_bounds(N, de, K / N)
        assert lo[~frozen].min() >= m[~frozen].min() * (1 - 1e-9) and hi[frozen].max() <= m[frozen].max() * (1 + 1e-9)
        assert hashlib.sha256(info.astype(np.int64).tobytes()).hexdigest()[:12] == h


def test_inv22b_ga_check_node_update_is_numerically_broken_above_140():
    """[PVD] INV-22b: 'bước f không làm tăng trung bình' SAI trong construction.py khi m ≳ 140: 1 − (1 − φ(m))² bị làm tròn
    về 0 và φ^{-1} trả ≈ 2967 thay cho ≈ m − 2,77. Với (1024,512): 100/512 bit thông tin mang giá trị GA bị thổi phồng.
    KHÔNG ảnh hưởng tập đóng băng (INV-22) và không chạm ứng viên nào của bộ xếp hạng trong mẫu thử (các vị trí đó là những
    bit tin cậy nhất), nhưng làm méo đặc trưng 'độ tin cậy GA' ở các vị trí ấy và hằng số chuẩn hoá của nó.
    KHÔNG ĐƯỢC SỬA construction.py mà không huấn luyện lại bộ xếp hạng: đặc trưng sẽ đổi tỉ lệ. Phép thử này giữ phản ví dụ."""
    from polarlib.construction import _phi, _phi_inv

    def fstep(x):
        return float(_phi_inv(1.0 - (1.0 - _phi(np.array([x]))) ** 2)[0])

    assert abs(fstep(100.0) - (100.0 - 4 * math.log(2))) < 0.1          # vùng còn đúng
    assert fstep(150.0) > 2900.0 and fstep(800.0) > 2900.0             # vùng hỏng: đầu ra LỚN HƠN đầu vào
    N, K = 1024, 512
    info, frozen, m = construct_ga(N, K, 2.0, 0.5)
    lo, hi = _ga_bounds(N, 2.0, 0.5)
    inflated = m > hi * (1 + 1e-9)                                     # giá trị trong mã vượt cả chặn trên của giá trị đúng
    assert 80 <= inflated[info].sum() <= 120 and not inflated[frozen].any() and (m >= 1.0e4).sum() >= 1   # đo 02/12: 100 và 7
    rng = np.random.default_rng(22)
    bits = rng.integers(0, 2, (2000, K), dtype=np.uint8)
    llr, _ = awgn_llr(encode(bits, info, N), ebn0_to_sigma(1.5, 0.5), rng)
    u, d = SCDecoder(N, frozen).decode(llr)
    wrong = np.any(u[:, info] != bits, axis=1)
    cand = build_candidates_v2(np.abs(d[:, info])[wrong], 32, 8, 0.3)
    assert wrong.sum() > 300 and not inflated[info][cand].any()


def test_inv23_channel_llr_is_consistent_gaussian():
    """[CM] INV-23: Eb/N0 tính trên bit dữ liệu, σ² = 1/(2R·10^{Eb/N0/10}); LLR = 2y/σ²; với từ mã toàn 0: trung bình 2/σ²,
    phương sai 4/σ² (điều kiện nhất quán: phương sai = 2·trung bình)."""
    rng = np.random.default_rng(23)
    for snr, R in ((1.5, 0.5), (2.0, 0.5), (3.0, 0.75), (1.5, 0.25)):
        sg = ebn0_to_sigma(snr, R)
        assert abs(sg ** 2 - 1.0 / (2 * R * 10 ** (snr / 10))) < 1e-12
        llr, y = awgn_llr(np.zeros((400, 1024), dtype=np.uint8), sg, rng)
        assert np.allclose(llr, 2 * y / sg ** 2, rtol=1e-5)
        mu, var = llr.mean(), llr.var()
        assert abs(mu - 2 / sg ** 2) < 0.02 * mu and abs(var - 2 * mu) < 0.03 * var


# =========================================================================== F. thống kê
def test_inv24_mcnemar_exact_equals_direct_binomial_and_is_symmetric():
    """[CM] INV-24: p McNemar chính xác = min(1, 2·Σ_{k ≤ min} C(n,k)/2^n); đối xứng; không tăng khi lệch nhiều hơn."""
    rng = np.random.default_rng(24)
    for _ in range(300):
        n01, n10 = int(rng.integers(0, 60)), int(rng.integers(0, 60))
        p = mcnemar_exact(PairedBinaryCounts(5, n01, n10, 7))
        n, m = n01 + n10, min(n01, n10)
        ref = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(m + 1)) / 2 ** n)
        assert abs(p - ref) < 1e-12 and 0 <= p <= 1
        assert p == mcnemar_exact(PairedBinaryCounts(5, n10, n01, 7))
    ps = [mcnemar_exact(PairedBinaryCounts(0, k, 40 - k, 0)) for k in range(0, 21)]
    assert all(x <= y + 1e-15 for x, y in zip(ps, ps[1:]))


def test_inv25_bootstrap_interval_is_not_degenerate_text_when_one_cell_is_zero():
    """[ĐO] INV-25 (C-096, 'CI degenerate' gõ cứng): khi n01 = 0 hoặc n10 = 0 khoảng bootstrap vẫn là một khoảng số, chứa ước
    lượng, và nằm về một phía của 0."""
    for c in (PairedBinaryCounts(1000, 12, 0, 30), PairedBinaryCounts(1000, 0, 9, 30)):
        lo, hi = paired_risk_difference_ci(c, reps=4000, seed=1)
        assert lo <= c.risk_difference <= hi and (lo >= 0 or hi <= 0) and hi > lo


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} tests passed.")

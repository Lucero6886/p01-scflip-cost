"""SCL có sao chép lười — CÙNG phép tính với polarlib.scl.SCLDecoder, nhanh hơn (EXP-023, 29/11/2026).

Bộ giải mã gốc, ở mỗi bit thông tin, hoán vị TOÀN BỘ bộ nhớ của mọi đường theo đường cha. Phần lớn bộ nhớ đó
không bao giờ được đọc lại trước khi bị ghi đè. Lớp dưới đây chỉ hoán vị phần còn "sống":

    P[s]  (LLR của nút đang xử lý ở tầng s)        còn sống  <=>  bit (s-1) của chỉ số lá i bằng 0
                                                     (đang ở nhánh TRÁI của nút đó; phép g sắp tới sẽ đọc P[s])
    LC[s] (từ mã con trái của nút ở tầng s)        còn sống  <=>  bit (s-1) của i bằng 1
                                                     (đang ở nhánh PHẢI; phép g vừa dùng và phép gộp tổng riêng sẽ đọc)
    U[:, :, :i]                                    chỉ các cột đã quyết định (các cột sau còn bằng 0 ở mọi đường)

Mọi phép số học (f, g, phạt, sắp xếp ổn định) giữ nguyên thứ tự và kiểu số, nên đầu ra (U, PM, x_hat) phải TRÙNG
TỪNG BIT với bộ gốc. `--selftest` kiểm điều đó (7 cấu hình), và kiểm thêm rằng với danh sách 1 đường thì SCL
cho đúng quyết định của bộ SC (4 mã); không dùng lớp này nếu selftest không qua.

    python3 scripts/scl_fast.py --selftest
"""
from __future__ import annotations
import sys, time, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT))
import numpy as np
from polarlib.scl import SCLDecoder, _pen, _gather
from polarlib.sc import g_func


class SCLDecoderLazy(SCLDecoder):
    def decode(self, llr: np.ndarray):
        B, N = llr.shape; n, L = self.n, self.L; assert N == self.N
        P = [np.zeros((B, L, 1 << s), dtype=np.float32) for s in range(n)]
        P.append(np.broadcast_to(llr[:, None, :], (B, L, N)).copy())
        LC = [None] + [np.zeros((B, L, 1 << (s - 1)), dtype=np.uint8) for s in range(1, n + 1)]
        PM = np.full((B, L), np.inf, dtype=np.float32); PM[:, 0] = 0.0
        U = np.zeros((B, L, N), dtype=np.uint8); x_hat = None
        for i in range(N):
            if i == 0:
                for s in range(n, 0, -1):
                    h = 1 << (s - 1); P[s - 1] = self.f(P[s][:, :, :h], P[s][:, :, h:]); self.ops["f"] += B * L * h
            else:
                z = (i & -i).bit_length() - 1; s0 = z + 1; h = 1 << (s0 - 1)
                P[s0 - 1] = g_func(P[s0][:, :, :h], P[s0][:, :, h:], LC[s0]); self.ops["g"] += B * L * h
                for s in range(s0 - 1, 0, -1):
                    h = 1 << (s - 1); P[s - 1] = self.f(P[s][:, :, :h], P[s][:, :, h:]); self.ops["f"] += B * L * h
            lam = P[0][:, :, 0]
            if self.frozen[i]:
                PM = PM + _pen(lam, 0, self.exact); self.ops["pm"] += B * L
                u = np.zeros((B, L), dtype=np.uint8)
            else:
                cand = np.concatenate([PM + _pen(lam, 0, self.exact), PM + _pen(lam, 1, self.exact)], axis=1)
                order = np.argsort(cand, axis=1, kind="stable")[:, :L]
                parent = (order % L).astype(np.int64); u = (order // L).astype(np.uint8)
                PM = np.take_along_axis(cand, order, axis=1)
                self.ops["pm"] += 2 * B * L; self.ops["sorts"] += B
                for s in range(1, n):                       # P[n] là LLR kênh, giống nhau ở mọi đường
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
            if i < N - 1:
                LC[s + 1] = c
            else:
                x_hat = c
        self.ops["frames"] += B
        return U, PM, x_hat


def selftest():
    from polarlib import construct_ga, encode, ebn0_to_sigma, awgn_llr
    rep = []
    for (N, K, design, L, snr, frames) in ((1024, 512, 2.0, 2, 2.0, 600), (1024, 512, 2.0, 2, 3.0, 600), (1024, 512, 2.0, 4, 1.5, 300),
                                           (512, 256, 2.0, 2, 2.5, 800), (128, 64, 2.0, 8, 2.0, 800), (1024, 768, 3.0, 2, 3.0, 400),
                                           (64, 32, 2.0, 2, 0.0, 2000)):
        info, frozen, _ = construct_ga(N, K, design, K / N); rng = np.random.default_rng([77, N, K, L])
        bits = rng.integers(0, 2, (frames, K), dtype=np.uint8); llr, _ = awgn_llr(encode(bits, info, N), ebn0_to_sigma(snr, K / N), rng)
        a, b = SCLDecoder(N, frozen, L), SCLDecoderLazy(N, frozen, L)
        t0 = time.perf_counter(); Ua, PMa, xa = a.decode(llr); ta = time.perf_counter() - t0
        t0 = time.perf_counter(); Ub, PMb, xb = b.decode(llr); tb = time.perf_counter() - t0
        ok = np.array_equal(Ua, Ub) and np.array_equal(PMa, PMb) and np.array_equal(xa, xb)
        fe = int(np.any(Ua[np.arange(frames), np.argmin(PMa, axis=1)][:, info] != bits, axis=1).sum())
        rep.append(ok); print(f"({N},{K}) L={L} {snr} dB {frames} khung: trùng từng bit = {ok}; khung lỗi {fe}; gốc {ta:.1f}s, lười {tb:.1f}s (×{ta / tb:.2f})")
        assert all(a.ops[k] == b.ops[k] for k in ("f", "g", "pm", "sorts", "frames"))
    assert all(rep), "KHÔNG trùng — không được dùng SCLDecoderLazy"
    # phép kiểm thứ hai: với danh sách 1 đường, SCL phải cho đúng quyết định của bộ SC (cả bản gốc lẫn bản lười)
    from polarlib import SCDecoder
    for (N, K, design, snr, frames) in ((1024, 512, 2.0, 2.0, 2000), (512, 256, 2.0, 1.5, 2000), (1024, 768, 3.0, 3.0, 1000), (1024, 256, 1.5, 1.0, 1000)):
        info, frozen, _ = construct_ga(N, K, design, K / N); rng = np.random.default_rng([78, N, K])
        bits = rng.integers(0, 2, (frames, K), dtype=np.uint8); llr, _ = awgn_llr(encode(bits, info, N), ebn0_to_sigma(snr, K / N), rng)
        u_sc, _ = SCDecoder(N, frozen).decode(llr); U1, _, _ = SCLDecoderLazy(N, frozen, 1).decode(llr); U0, _, _ = SCLDecoder(N, frozen, 1).decode(llr)
        ok = np.array_equal(U1[:, 0, :], u_sc) and np.array_equal(U0[:, 0, :], u_sc)
        print(f"({N},{K}) {snr} dB {frames} khung: SCL với L = 1 trùng SC = {ok}"); assert ok
    print("SELFTEST OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else print(__doc__)

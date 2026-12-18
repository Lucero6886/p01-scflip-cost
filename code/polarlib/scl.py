"""SCL / CA-SCL decoder theo path metric miền LLR (Balatsoukas-Stimming 2015),
vector hóa đồng thời theo (batch, list).

Cấu trúc bộ nhớ (theo Tal–Vardy, dạng mảng):
- P[s]: (B, L, 2^s) LLR của node đang hoạt động ở tầng s (s=0: lá, s=n: gốc).
- LC[s]: (B, L, 2^(s-1)) codeword con TRÁI của node đang hoạt động ở tầng s
  (cần cho phép g khi sang con phải).
- PM: (B, L) path metric (nhỏ = tốt); pen(lam,u) = log(1+exp(-(1-2u)*lam)).
- mode='minsum': pen = relu(-(1-2u)*lam) (xấp xỉ phần cứng).

Fork tại bit thông tin: 2L ứng viên, argsort ổn định, giữ L path tốt nhất,
hoán vị toàn bộ bộ nhớ theo path cha bằng take_along_axis.
"""
from __future__ import annotations

import numpy as np

from .sc import f_exact, f_minsum, g_func


def _pen(lam: np.ndarray, u: int, exact: bool) -> np.ndarray:
    t = lam if u == 0 else -lam
    if exact:
        return np.maximum(-t, 0.0) + np.log1p(np.exp(-np.abs(t)))
    return np.maximum(-t, 0.0)


def _gather(a: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """a: (B, L, ...), parent: (B, L) -> a[b, parent[b,l], ...]."""
    idx = parent.reshape(parent.shape + (1,) * (a.ndim - 2))
    return np.take_along_axis(a, idx, axis=1)


class SCLDecoder:
    def __init__(self, N: int, frozen_mask: np.ndarray, L: int, mode: str = "exact"):
        self.N = int(N)
        self.n = int(np.log2(N))
        assert 2 ** self.n == self.N
        self.frozen = np.asarray(frozen_mask, dtype=bool)
        self.L = int(L)
        if mode not in {"exact", "minsum"}:
            raise ValueError(f"mode phải là 'exact' hoặc 'minsum', nhận {mode!r}")
        self.exact = (mode == "exact")
        self.f = f_exact if self.exact else f_minsum
        self.mode = mode
        self.reset_ops()

    def reset_ops(self):
        self.ops = {"f": 0, "g": 0, "pm": 0, "sorts": 0, "copied_bytes": 0,
                    "frames": 0}

    def decode(self, llr: np.ndarray):
        """llr: (B, N) float32.

        Trả về (U (B, L, N) uint8, PM (B, L) float32, x_hat (B, L, N) uint8).
        """
        B, N = llr.shape
        n, L = self.n, self.L
        assert N == self.N
        P = [np.zeros((B, L, 1 << s), dtype=np.float32) for s in range(n)]
        P.append(np.broadcast_to(llr[:, None, :], (B, L, N)).copy())
        LC = [None] + [np.zeros((B, L, 1 << (s - 1)), dtype=np.uint8)
                       for s in range(1, n + 1)]
        PM = np.full((B, L), np.inf, dtype=np.float32)
        PM[:, 0] = 0.0
        U = np.zeros((B, L, N), dtype=np.uint8)
        x_hat = None
        ar = np.arange  # alias

        for i in range(N):
            # 1) Tính LLR lá thứ i
            if i == 0:
                for s in range(n, 0, -1):
                    h = 1 << (s - 1)
                    P[s - 1] = self.f(P[s][:, :, :h], P[s][:, :, h:])
                    self.ops["f"] += B * L * h
            else:
                z = (i & -i).bit_length() - 1  # count trailing zeros
                s0 = z + 1
                h = 1 << (s0 - 1)
                P[s0 - 1] = g_func(P[s0][:, :, :h], P[s0][:, :, h:], LC[s0])
                self.ops["g"] += B * L * h
                for s in range(s0 - 1, 0, -1):
                    h = 1 << (s - 1)
                    P[s - 1] = self.f(P[s][:, :, :h], P[s][:, :, h:])
                    self.ops["f"] += B * L * h
            lam = P[0][:, :, 0]  # (B, L)

            # 2) Quyết định / fork path
            if self.frozen[i]:
                PM = PM + _pen(lam, 0, self.exact)
                self.ops["pm"] += B * L
                u = np.zeros((B, L), dtype=np.uint8)
            else:
                cand = np.concatenate(
                    [PM + _pen(lam, 0, self.exact), PM + _pen(lam, 1, self.exact)],
                    axis=1)  # (B, 2L): [u=0 | u=1]
                order = np.argsort(cand, axis=1, kind="stable")[:, :L]
                parent = (order % L).astype(np.int64)
                u = (order // L).astype(np.uint8)
                PM = np.take_along_axis(cand, order, axis=1)
                self.ops["pm"] += 2 * B * L
                self.ops["sorts"] += B
                # Hoán vị bộ nhớ theo path cha
                for s in range(1, n):
                    P[s] = _gather(P[s], parent)
                    self.ops["copied_bytes"] += P[s].nbytes
                for s in range(1, n + 1):
                    LC[s] = _gather(LC[s], parent)
                    self.ops["copied_bytes"] += LC[s].nbytes
                U = _gather(U, parent)
                self.ops["copied_bytes"] += U.nbytes
            U[:, :, i] = u

            # 3) Lan truyền partial sum
            c = u[:, :, None]
            ii, s = i, 0
            while ii & 1:
                c = np.concatenate([LC[s + 1] ^ c, c], axis=2)
                ii >>= 1
                s += 1
            if i < N - 1:
                LC[s + 1] = c
            else:
                x_hat = c
        self.ops["frames"] += B
        return U, PM, x_hat

    @staticmethod
    def analytic_ops(N: int, L: int, K_info: int) -> dict:
        """Đếm đúng các phép mà implementation thực hiện trên một frame.

        Frozen bit chỉ cập nhật ``L`` path metric và không sort; information
        bit cập nhật ``2L`` metric rồi sort/prune một lần. ``K_info`` vì thế
        là tham số bắt buộc, tránh ngầm coi mọi bit đều là information bit.
        """
        n = int(np.log2(N))
        if not (0 <= K_info <= N):
            raise ValueError("K_info phải nằm trong [0, N]")
        return {"f_per_frame": L * N * n // 2, "g_per_frame": L * N * n // 2,
                "pm_updates_per_frame": L * (N - K_info) + 2 * L * K_info,
                "sorts_per_frame": K_info, "sort_width": 2 * L}


def select_path_ca(U: np.ndarray, PM: np.ndarray, info_set: np.ndarray,
                   crc=None, k_data: int | None = None):
    """Chọn path đầu ra.

    - crc=None: chọn path có PM nhỏ nhất (SCL thuần).
    - crc!=None: CA-SCL — path PM nhỏ nhất trong các path qua CRC;
      nếu không path nào qua CRC thì lấy PM nhỏ nhất (đánh dấu crc_fail).
    Trả về (data_bits (B, K_data), diag dict).
    """
    B, L, N = U.shape
    info_bits = U[:, :, info_set]  # (B, L, K_total)
    if crc is None:
        sel = np.argmin(PM, axis=1)
        kd = info_bits.shape[2] if k_data is None else k_data
        data = info_bits[np.arange(B), sel, :kd]
        return data, {"sel": sel, "crc_pass_any": None}
    ok = crc.check(info_bits)  # (B, L)
    # Sửa F3 (AUDIT 25/07): phép cộng 1e12 float32 trước đây làm PM chìm dưới
    # độ phân giải float32 khi MỌI path trượt CRC => argmin thoái hóa về path 0
    # (vô hại với FER nhưng sai đặc tả fallback và ảnh hưởng BER). Chọn hai tầng
    # bằng np.where: có path pass => min PM trong nhóm pass; không => min PM
    # toàn cục ĐÚNG.
    pm_masked = np.where(ok, PM, np.float32(np.inf))
    any_ok = ok.any(axis=1)
    sel = np.where(any_ok, np.argmin(pm_masked, axis=1), np.argmin(PM, axis=1))
    kd = crc.k if k_data is None else k_data
    data = info_bits[np.arange(B), sel, :kd]
    return data, {"sel": sel, "crc_pass_any": any_ok, "ok": ok,
                  "fallback_minpm": ~any_ok}

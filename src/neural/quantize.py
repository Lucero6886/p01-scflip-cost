"""PTQ INT8/6/4 cho các thành phần NN của bộ giải mã selective — GĐ8 v1.

Nguyên tắc thiết kế (deployment-aware, không đổi thuật toán):
1. FOLD TRƯỚC, LƯỢNG TỬ SAU — mọi phép "phụ" biến mất khỏi runtime:
   - chuẩn hóa (mu, sd) gấp vào (W, b) tầng 1;
   - với detector: Platt (a, b) + ngưỡng η gấp thành MỘT ngưỡng SỐ NGUYÊN trên
     bộ tích lũy ⇒ suy diễn không cần sigmoid, không cần chuẩn hóa, không cần
     dequantize: `activate ⇔ accum_int > thr_int` (tương đương CHÍNH XÁC với
     so sánh trên thang float của mô hình đã lượng tử — chứng minh: accum ∈ ℤ,
     s_w > 0 ⇒ accum > (z_thr−b_f)/s_w ⇔ accum > floor(·) — có unit test).
2. Thang vào PER-FEATURE s_x gấp vào HÀNG trọng số (chuẩn "fold input scales
   into weights") ⇒ matmul thuần INTb×INTb → INT32, không nhân thang lúc chạy.
3. Trọng số: đối xứng per-tensor, q = round(W̃/s_w), s_w = max|W̃|/qmax.
4. Ranker: requantize sau ReLU bằng nhân tử M = s_w1/s_h (phần cứng: fixed-point)
   + bias; XẾP HẠNG chỉ cần accum INT32 tầng cuối (thang dương, bias chung mọi
   ứng viên ⇒ argsort bất biến).
5. Calibration: percentile 99.9 của |x| trên TRAIN — không đụng val/test/71001.
"""
from __future__ import annotations

import numpy as np

_TINY = 1e-12


def _sx(Xcal: np.ndarray, qmax: int, pct: float = 99.9) -> np.ndarray:
    """Thang vào per-feature từ calibration (F, d) -> (d,)."""
    s = np.percentile(np.abs(Xcal), pct, axis=0) / qmax
    return np.maximum(s, _TINY)


def _qw(W: np.ndarray, qmax: int):
    s = max(float(np.abs(W).max()) / qmax, _TINY)
    return np.clip(np.round(W / s), -qmax, qmax).astype(np.int64), s


def _qx(X: np.ndarray, s_x: np.ndarray, qmax: int) -> np.ndarray:
    return np.clip(np.round(X / s_x), -qmax, qmax).astype(np.int64)


class QuantLR:
    """Detector LR lượng tử: activate(X_raw) hoàn toàn số nguyên."""

    FIELDS = ("qW", "s_x", "s_w", "b_f", "z_thr", "thr_int", "bits")

    @classmethod
    def build(cls, det, platt_a: float, platt_b: float, eta: float,
              Xcal: np.ndarray, bits: int = 8):
        self = cls()
        qmax = 2 ** (bits - 1) - 1
        Wf = det.W / det.sd                      # fold chuẩn hóa
        b_f = float(det.b - (det.mu / det.sd) @ det.W)
        # fold Platt + η thành ngưỡng trên logit: p>η ⇔ z > (logit(η)−b)/a
        z_thr = float((np.log(eta / (1.0 - eta)) - platt_b) / platt_a)
        s_x = _sx(Xcal, qmax)
        qW, s_w = _qw(Wf * s_x, qmax)            # fold s_x vào trọng số
        thr_int = int(np.floor((z_thr - b_f) / s_w))
        self.qW, self.s_x, self.s_w, self.b_f = qW, s_x, float(s_w), b_f
        self.z_thr, self.thr_int, self.bits, self.qmax = z_thr, thr_int, bits, qmax
        return self

    def accum(self, X: np.ndarray) -> np.ndarray:
        return _qx(X, self.s_x, self.qmax) @ self.qW

    def activate(self, X: np.ndarray) -> np.ndarray:
        return self.accum(X) > self.thr_int

    def z_float(self, X: np.ndarray) -> np.ndarray:
        """Logit xấp xỉ (chẩn đoán): s_w·accum + b_f."""
        return self.s_w * self.accum(X) + self.b_f

    def memory_bytes(self) -> int:
        # trọng số INTb + ngưỡng INT32 (+ thang s_x gấp vào trích đặc trưng)
        return self.qW.size * self.bits // 8 + 4

    def save(self, path):
        np.savez(path, qW=self.qW, s_x=self.s_x, s_w=np.float64(self.s_w),
                 b_f=np.float64(self.b_f), z_thr=np.float64(self.z_thr),
                 thr_int=np.int64(self.thr_int), bits=np.int64(self.bits))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        self = cls()
        self.qW, self.s_x = z["qW"], z["s_x"]
        self.s_w, self.b_f = float(z["s_w"]), float(z["b_f"])
        self.z_thr, self.thr_int = float(z["z_thr"]), int(z["thr_int"])
        self.bits = int(z["bits"]); self.qmax = 2 ** (self.bits - 1) - 1
        return self


class QuantRanker:
    """MLPRanker lượng tử: scores(X_raw (F,C,d)) -> INT (F,C); argsort bất biến."""

    @classmethod
    def build(cls, ranker, mu: np.ndarray, sd: np.ndarray,
              Xcal: np.ndarray, bits: int = 8):
        """Xcal: (M, d) đặc trưng THÔ (chưa chuẩn hóa) từ TRAIN."""
        self = cls()
        qmax = 2 ** (bits - 1) - 1
        W1f = ranker.W1 / sd[:, None]            # (d, h)
        b1f = ranker.b1 - (mu / sd) @ ranker.W1  # (h,)
        s_x = _sx(Xcal, qmax)
        qW1, s_w1 = _qw(W1f * s_x[:, None], qmax)
        # calibration cho thang kích hoạt ẩn
        acc1 = _qx(Xcal, s_x, qmax) @ qW1        # (M, h) int
        A = np.maximum(s_w1 * acc1 + b1f, 0.0)
        s_h = max(float(np.percentile(A, 99.9)) / qmax, _TINY)
        qW2, s_w2 = _qw(ranker.W2[:, 0] * s_h, qmax)
        self.s_x, self.qW1, self.s_w1 = s_x, qW1, float(s_w1)
        self.b1f, self.s_h = b1f, float(s_h)
        self.qW2, self.s_w2 = qW2, float(s_w2)
        self.b2 = float(ranker.b2[0])
        self.bits, self.qmax = bits, qmax
        # nhân tử requant (phần cứng: fixed-point) + bias trên thang s_h
        self.M1 = self.s_w1 / self.s_h
        self.b1_h = b1f / self.s_h
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        """X (F,C,d) thô -> accum INT tầng cuối (F,C). Xếp hạng dùng trực tiếp."""
        qx = _qx(X, self.s_x, self.qmax)
        acc1 = qx @ self.qW1                                   # (F,C,h) int
        q_h = np.clip(np.round(self.M1 * acc1 + self.b1_h), 0, self.qmax
                      ).astype(np.int64)                       # ReLU + requant
        return q_h @ self.qW2                                  # (F,C) int

    def logits_float(self, X: np.ndarray) -> np.ndarray:
        return self.s_w2 * self.scores(X) + self.b2

    def memory_bytes(self) -> int:
        w = (self.qW1.size + self.qW2.size) * self.bits // 8
        aux = (self.s_x.size + self.b1f.size + 4) * 4          # thang + bias + hằng
        return w + aux

    def save(self, path):
        np.savez(path, s_x=self.s_x, qW1=self.qW1, s_w1=np.float64(self.s_w1),
                 b1f=self.b1f, s_h=np.float64(self.s_h), qW2=self.qW2,
                 s_w2=np.float64(self.s_w2), b2=np.float64(self.b2),
                 bits=np.int64(self.bits))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        self = cls()
        self.s_x, self.qW1, self.s_w1 = z["s_x"], z["qW1"], float(z["s_w1"])
        self.b1f, self.s_h = z["b1f"], float(z["s_h"])
        self.qW2, self.s_w2 = z["qW2"], float(z["s_w2"])
        self.b2 = float(z["b2"])
        self.bits = int(z["bits"]); self.qmax = 2 ** (self.bits - 1) - 1
        self.M1 = self.s_w1 / self.s_h
        self.b1_h = self.b1f / self.s_h
        return self

"""MLP ranker NumPy thuần cho GĐ5 — nhỏ, tự chủ, đếm MAC chính xác.

Kiến trúc: mỗi ứng viên (d đặc trưng) -> Dense(h, ReLU) -> Dense(1) -> logit;
softmax trên C ứng viên của một frame; loss cross-entropy (listwise ranking).
Chỉ dùng phép toán INT8-friendly (matmul + ReLU) để sẵn sàng lượng tử hóa GĐ8.

Huấn luyện: Adam, seed cố định. Kiểm chứng: gradient check số học (gradcheck).
"""
from __future__ import annotations

import numpy as np


class MLPRanker:
    def __init__(self, d_in: int, hidden: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        s1 = np.sqrt(2.0 / d_in)
        s2 = np.sqrt(2.0 / hidden)
        self.W1 = rng.normal(0, s1, (d_in, hidden)).astype(np.float64)
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, s2, (hidden, 1)).astype(np.float64)
        self.b2 = np.zeros(1)
        self.d_in, self.hidden = d_in, hidden

    # ---------- thống kê chi phí ----------
    def param_count(self) -> int:
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def macs_per_frame(self, C: int) -> int:
        """MAC cho một lần suy diễn trên C ứng viên."""
        return C * (self.d_in * self.hidden + self.hidden)

    def memory_bytes(self, bits: int = 32) -> int:
        return self.param_count() * bits // 8

    # ---------- forward / backward ----------
    def logits(self, X: np.ndarray) -> np.ndarray:
        """X: (F, C, d) -> (F, C)."""
        Z1 = X @ self.W1 + self.b1          # (F, C, h)
        A1 = np.maximum(Z1, 0.0)
        Z2 = A1 @ self.W2 + self.b2         # (F, C, 1)
        return Z2[..., 0]

    def loss_grad(self, X: np.ndarray, y: np.ndarray):
        """Cross-entropy softmax theo ứng viên. y: (F,) chỉ số đúng (>=0)."""
        F = X.shape[0]
        Z1 = X @ self.W1 + self.b1
        A1 = np.maximum(Z1, 0.0)
        logit = (A1 @ self.W2 + self.b2)[..., 0]          # (F, C)
        m = logit.max(axis=1, keepdims=True)
        e = np.exp(logit - m)
        p = e / e.sum(axis=1, keepdims=True)              # (F, C)
        loss = -np.mean(np.log(np.maximum(p[np.arange(F), y], 1e-12)))
        dlogit = p.copy()
        dlogit[np.arange(F), y] -= 1.0
        dlogit /= F                                        # (F, C)
        dW2 = np.einsum("fch,fc->h", A1, dlogit)[:, None]
        db2 = np.array([dlogit.sum()])
        dA1 = dlogit[..., None] * self.W2[None, None, :, 0]  # (F, C, h)
        dZ1 = dA1 * (Z1 > 0)
        dW1 = np.einsum("fcd,fch->dh", X, dZ1)
        db1 = dZ1.sum(axis=(0, 1))
        return loss, (dW1, db1, dW2, db2), p

    # ---------- Adam ----------
    def init_adam(self):
        self._m = [np.zeros_like(t) for t in (self.W1, self.b1, self.W2, self.b2)]
        self._v = [np.zeros_like(t) for t in (self.W1, self.b1, self.W2, self.b2)]
        self._t = 0

    def adam_step(self, grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        params = (self.W1, self.b1, self.W2, self.b2)
        for k, (p, g) in enumerate(zip(params, grads)):
            self._m[k] = b1 * self._m[k] + (1 - b1) * g
            self._v[k] = b2 * self._v[k] + (1 - b2) * g * g
            mh = self._m[k] / (1 - b1 ** self._t)
            vh = self._v[k] / (1 - b2 ** self._t)
            p -= lr * mh / (np.sqrt(vh) + eps)

    # ---------- lưu / nạp ----------
    def save(self, path, extra: dict | None = None):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 **(extra or {}))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        m = cls(z["W1"].shape[0], z["W1"].shape[1])
        m.W1, m.b1 = z["W1"], z["b1"]
        m.W2, m.b2 = z["W2"], z["b2"]
        return m, z


def gradcheck(seed: int = 0, eps: float = 1e-6,
              atol: float = 1e-8) -> float:
    """So sánh gradient giải tích với sai phân hữu hạn.

    Trả về sai số tương đối lớn nhất, nhưng xem chênh lệch tuyệt đối không quá
    ``atol`` là nhiễu làm tròn. Quy tắc hỗn hợp này tránh báo FAIL giả khi cả
    gradient số lẫn gradient giải tích đều xấp xỉ 0 (đặc biệt bias đầu ra của
    softmax, có tổng gradient bằng 0 theo cấu trúc).
    """
    rng = np.random.default_rng(seed)
    m = MLPRanker(5, 7, seed=1)
    X = rng.normal(size=(4, 6, 5))
    y = rng.integers(0, 6, 4)
    _, grads, _ = m.loss_grad(X, y)
    worst = 0.0
    for pi, p in enumerate((m.W1, m.b1, m.W2, m.b2)):
        it = np.nditer(p, flags=["multi_index"])
        for _ in range(min(p.size, 20)):
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + eps
            l1, _, _ = m.loss_grad(X, y)
            p[idx] = old - eps
            l2, _, _ = m.loss_grad(X, y)
            p[idx] = old
            num = (l1 - l2) / (2 * eps)
            ana = grads[pi][idx]
            abs_err = abs(num - ana)
            rel = (abs_err if abs_err <= atol else
                   abs_err / max(atol, abs(num) + abs(ana)))
            worst = max(worst, rel)
            it.iternext()
    return worst

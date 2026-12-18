"""Failure detector cho SC polar decoder — GĐ6.

Bài toán: từ đặc trưng độ tin cậy của MỘT lần giải mã SC, ước lượng
p_fail = P(frame sai). Vai trò trong selective neural-assisted SC:
    p_fail > η  → gọi correction module;  p_fail ≤ η → giữ output SC.

Hai mô hình (đều luôn-chạy trên MỌI frame nên phải cực nhỏ):
- LogisticDetector: hồi quy logistic D+1 tham số — giải thích được bằng hệ số,
  lượng tử hóa tầm thường (1 tích vô hướng).
- MLPDetector: D → H (ReLU) → 1 (sigmoid) — chỉ matmul+ReLU (INT8-friendly).

Kỷ luật: weighted BCE (sample_weight khôi phục phân bố thật + pos_weight chống
mất cân bằng lớp); temperature scaling hiệu chỉnh trên VAL; mọi metric có
trọng số; gradient kiểm chứng số học (gradcheck_*).
"""
from __future__ import annotations

import json

import numpy as np


def _sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _softplus(z):
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))


def _wbce(z, y, w, pos_w):
    """Weighted BCE với logits; trả (loss, dL/dz)."""
    cw = w * np.where(y == 1, pos_w, 1.0)
    loss = float(np.sum(cw * (y * _softplus(-z) + (1 - y) * _softplus(z)))
                 / np.sum(cw))
    dz = cw * (_sigmoid(z) - y) / np.sum(cw)
    return loss, dz


class _BaseDetector:
    def __init__(self, d_in):
        self.d_in = int(d_in)
        self.mu = np.zeros(d_in)
        self.sd = np.ones(d_in)
        self.T = 1.0                      # temperature (hiệu chỉnh trên val)
        self.feature_names = None

    def set_standardization(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8

    def _z(self, X):                      # chuẩn hóa
        return (X - self.mu) / self.sd

    def logits(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        return _sigmoid(self.logits(X) / self.T)

    # ----- chi phí (always-on: chạy trên MỌI frame) -----
    def param_count(self):
        raise NotImplementedError

    def macs_per_frame(self):
        raise NotImplementedError

    def save(self, path, extra=None):
        np.savez(path, **self._tensors(),
                 mu=self.mu, sd=self.sd, T=np.float64(self.T),
                 meta=json.dumps(extra or {}, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        m = cls._from_tensors(z)
        m.mu, m.sd, m.T = z["mu"], z["sd"], float(z["T"])
        meta = json.loads(str(z["meta"]))
        return m, meta


class LogisticDetector(_BaseDetector):
    def __init__(self, d_in, seed=0):
        super().__init__(d_in)
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.01, d_in)
        self.b = 0.0

    def logits(self, X):
        return self._z(X) @ self.W + self.b

    def fit(self, X, y, w, pos_w, epochs=300, lr=0.05, batch=8192, seed=0):
        self.set_standardization(X)
        Z = self._z(X)
        rng = np.random.default_rng(seed)
        mW = vW = 0.0; mb = vb = 0.0; t = 0
        for ep in range(epochs):
            idx = rng.permutation(len(Z))
            for k in range(0, len(Z), batch):
                sl = idx[k:k + batch]
                z = Z[sl] @ self.W + self.b
                _, dz = _wbce(z, y[sl], w[sl], pos_w)
                gW = Z[sl].T @ dz
                gb = dz.sum()
                t += 1
                mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
                mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
                self.W -= lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
                self.b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
        return self

    def param_count(self):
        return self.W.size + 1

    def macs_per_frame(self):
        return self.d_in            # 1 tích vô hướng

    def coefficients(self):
        """Hệ số trên đặc trưng ĐÃ chuẩn hóa (so sánh được về độ lớn)."""
        return dict(W=self.W.tolist(), b=float(self.b))

    def _tensors(self):
        return dict(W=self.W, b=np.float64(self.b))

    @classmethod
    def _from_tensors(cls, z):
        m = cls(z["W"].shape[0])
        m.W = z["W"].copy(); m.b = float(z["b"])
        return m


class MLPDetector(_BaseDetector):
    def __init__(self, d_in, hidden=8, seed=0):
        super().__init__(d_in)
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), hidden)
        self.b2 = 0.0
        self.hidden = hidden

    def logits(self, X):
        A = np.maximum(self._z(X) @ self.W1 + self.b1, 0.0)
        return A @ self.W2 + self.b2

    def _loss_grad(self, Z, y, w, pos_w):
        H = Z @ self.W1 + self.b1
        A = np.maximum(H, 0.0)
        z = A @ self.W2 + self.b2
        loss, dz = _wbce(z, y, w, pos_w)
        gW2 = A.T @ dz
        gb2 = dz.sum()
        dA = np.outer(dz, self.W2) * (H > 0)
        gW1 = Z.T @ dA
        gb1 = dA.sum(axis=0)
        return loss, (gW1, gb1, gW2, gb2)

    def fit(self, X, y, w, pos_w, epochs=200, lr=5e-3, batch=4096, seed=0):
        self.set_standardization(X)
        Z = self._z(X)
        rng = np.random.default_rng(seed)
        params = [self.W1, self.b1, self.W2]
        m = [np.zeros_like(p) for p in params] + [0.0]
        v = [np.zeros_like(p) for p in params] + [0.0]
        t = 0
        for ep in range(epochs):
            idx = rng.permutation(len(Z))
            for k in range(0, len(Z), batch):
                sl = idx[k:k + batch]
                _, (gW1, gb1, gW2, gb2) = self._loss_grad(Z[sl], y[sl], w[sl], pos_w)
                t += 1
                for i, (p, g) in enumerate(zip(params, (gW1, gb1, gW2))):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    p -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
                m[3] = 0.9 * m[3] + 0.1 * gb2
                v[3] = 0.999 * v[3] + 0.001 * gb2 * gb2
                self.b2 -= lr * (m[3] / (1 - 0.9 ** t)) / (np.sqrt(v[3] / (1 - 0.999 ** t)) + 1e-8)
        return self

    def param_count(self):
        return self.W1.size + self.b1.size + self.W2.size + 1

    def macs_per_frame(self):
        return self.d_in * self.hidden + self.hidden

    def _tensors(self):
        return dict(W1=self.W1, b1=self.b1, W2=self.W2, b2=np.float64(self.b2))

    @classmethod
    def _from_tensors(cls, z):
        m = cls(z["W1"].shape[0], z["W1"].shape[1])
        m.W1, m.b1 = z["W1"].copy(), z["b1"].copy()
        m.W2, m.b2 = z["W2"].copy(), float(z["b2"])
        return m


def gradcheck_mlp(eps=1e-6, seed=0):
    rng = np.random.default_rng(seed)
    m = MLPDetector(5, hidden=4, seed=1)
    Z = rng.normal(size=(30, 5))
    y = rng.integers(0, 2, 30).astype(float)
    w = rng.uniform(0.5, 2.0, 30)
    _, grads = m._loss_grad(Z, y, w, pos_w=3.0)
    worst = 0.0
    tensors = [m.W1, m.b1, m.W2]
    for pi, p in enumerate(tensors):
        it = np.nditer(p, flags=["multi_index"])
        for _ in range(min(p.size, 15)):
            ix = it.multi_index
            old = p[ix]
            p[ix] = old + eps; l1, _ = m._loss_grad(Z, y, w, 3.0)
            p[ix] = old - eps; l2, _ = m._loss_grad(Z, y, w, 3.0)
            p[ix] = old
            num = (l1 - l2) / (2 * eps)
            worst = max(worst, abs(num - grads[pi][ix]) /
                        max(1e-8, abs(num) + abs(grads[pi][ix])))
            it.iternext()
    return worst


# ---------------------- hiệu chỉnh & metric (có trọng số) ----------------------
def fit_temperature(logits, y, w):
    """Chọn T tối thiểu weighted BCE trên VAL (grid log 0.25–4)."""
    best_T, best_L = 1.0, np.inf
    for T in np.exp(np.linspace(np.log(0.25), np.log(4.0), 121)):
        p = _sigmoid(logits / T)
        L = float(np.sum(w * (y * -np.log(np.maximum(p, 1e-12)) +
                              (1 - y) * -np.log(np.maximum(1 - p, 1e-12)))) / np.sum(w))
        if L < best_L:
            best_L, best_T = L, float(T)
    return best_T


def fit_platt(logits, y, w, epochs=800, lr=0.05):
    """Platt scaling ĐỦ HAI THAM SỐ p = sigmoid(a·z + b), fit trên VAL.

    Khác temperature (chỉ a=1/T, b=0): b sửa được DỊCH PRIOR do huấn luyện
    với pos_weight — nguyên nhân ECE cao đã ghi trong failure_detector_report
    (hạn chế 1). Trả về (a, b).
    """
    a, b = 1.0, 0.0
    ma = va = mb = vb = 0.0
    W = np.sum(w)
    for t in range(1, epochs + 1):
        z = a * logits + b
        dz = w * (_sigmoid(z) - y) / W
        ga = float(np.sum(dz * logits))
        gb = float(np.sum(dz))
        ma = 0.9 * ma + 0.1 * ga; va = 0.999 * va + 0.001 * ga * ga
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        a -= lr * (ma / (1 - 0.9 ** t)) / (np.sqrt(va / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return float(a), float(b)


def weighted_metrics(p, y, w, eta):
    act = p > eta
    W = w.sum()
    w1 = w[y == 1].sum(); w0 = w[y == 0].sum()
    tp = w[act & (y == 1)].sum(); fp = w[act & (y == 0)].sum()
    fn = w[~act & (y == 1)].sum(); tn = w[~act & (y == 0)].sum()
    recall = tp / w1 if w1 else np.nan
    precision = tp / max(tp + fp, 1e-12)
    return dict(eta=float(eta),
                activation_rate=float((tp + fp) / W),
                accuracy=float((tp + tn) / W),
                precision=float(precision),
                recall=float(recall),
                f1=float(2 * precision * recall / max(precision + recall, 1e-12)),
                fpr=float(fp / w0) if w0 else np.nan,
                fnr=float(fn / w1) if w1 else np.nan,
                missed_failure_rate_abs=float(fn / W),
                unnecessary_activation_rate_abs=float(fp / W))


def weighted_roc(p, y, w):
    order = np.argsort(-p, kind="stable")
    y, w = y[order], w[order]
    tp = np.cumsum(w * (y == 1)); fp = np.cumsum(w * (y == 0))
    tpr = tp / max(tp[-1], 1e-12); fpr = fp / max(fp[-1], 1e-12)
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def expected_calibration_error(p, y, w, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    W = w.sum()
    diagram = []
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1.0)
        if w[m].sum() == 0:
            continue
        conf = float(np.average(p[m], weights=w[m]))
        acc = float(np.average(y[m], weights=w[m]))
        ece += w[m].sum() / W * abs(conf - acc)
        diagram.append((conf, acc, float(w[m].sum() / W)))
    return float(ece), diagram

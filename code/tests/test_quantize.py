"""Unit tests PTQ (GĐ8): fold đúng, ngưỡng nguyên chính xác, INT8 trung thực."""
import sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT))

import numpy as np

from polarlib.mlp import MLPRanker
from src.neural.failure_detector import LogisticDetector, _sigmoid
from src.neural.quantize import QuantLR, QuantRanker

rng = np.random.default_rng(7)
PASS = 0


def check(name, ok):
    global PASS
    assert ok, name
    PASS += 1
    print(f"  [OK] {name}")


# ---------- 1. Fold (mu, sd) vào (W, b): tương đương float chính xác ----------
det = LogisticDetector(12, seed=3)
det.W = rng.normal(0, 1, 12)
det.b = 0.37
det.mu = rng.normal(2, 1, 12)
det.sd = rng.uniform(0.5, 3, 12)
X = rng.normal(2, 2, (500, 12))
Wf = det.W / det.sd
bf = det.b - (det.mu / det.sd) @ det.W
check("fold LR: z_folded ≡ z_float (atol 1e-9)",
      np.allclose(X @ Wf + bf, det.logits(X), atol=1e-9))

rk = MLPRanker(10, 24, seed=5)
mu = rng.normal(1, 0.5, 10); sd = rng.uniform(0.5, 2, 10)
Xr = rng.normal(1, 1.5, (60, 8, 10))
W1f = rk.W1 / sd[:, None]; b1f = rk.b1 - (mu / sd) @ rk.W1
Z1 = np.maximum(Xr @ W1f + b1f, 0.0)
check("fold ranker: logits_folded ≡ logits((X-mu)/sd) (atol 1e-9)",
      np.allclose((Z1 @ rk.W2 + rk.b2)[..., 0], rk.logits((Xr - mu) / sd), atol=1e-9))

# ---------- 2. Ngưỡng NGUYÊN của detector: tương đương CHÍNH XÁC ----------
a_p, b_p, eta = 1.1, -2.5, 0.0137
q = QuantLR.build(det, a_p, b_p, eta, Xcal=rng.normal(2, 2, (4000, 12)), bits=8)
acc = q.accum(X)
z_q = q.s_w * acc + q.b_f
check("thr_int: (accum > thr_int) ≡ (z_lượng_tử > z_thr) trên 500 mẫu",
      np.array_equal(acc > q.thr_int, z_q > q.z_thr))

# ---------- 3. Trung thực INT8 trên dữ liệu cùng phân bố calibration ----------
zf = X @ Wf + bf
check("LR INT8: tương quan logit float/quant > 0.999",
      np.corrcoef(zf, z_q)[0, 1] > 0.999)
p_float_act = _sigmoid(a_p * zf + b_p) > eta
agree = float(np.mean(p_float_act == q.activate(X)))
check(f"LR INT8: quyết định trùng float ≥ 95% (đo được {agree:.3f})", agree >= 0.95)

qr = QuantRanker.build(rk, mu, sd, Xcal=rng.normal(1, 1.5, (5000, 10)), bits=8)
lf = rk.logits((Xr - mu) / sd)
lq = qr.logits_float(Xr)
corr = np.corrcoef(lf.ravel(), lq.ravel())[0, 1]
check(f"ranker INT8: tương quan logit > 0.99 (đo được {corr:.4f})", corr > 0.99)
top1 = float(np.mean(np.argmax(lf, 1) == np.argmax(lq, 1)))
check(f"ranker INT8: top-1 trùng float ≥ 90% (đo được {top1:.3f})", top1 >= 0.90)

print(f"{PASS}/7 tests passed.")

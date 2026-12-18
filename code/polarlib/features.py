"""Đặc trưng codeword-invariant cho bộ xếp hạng vị trí flip (GĐ5).

Nguyên tắc thiết kế (bám ROADMAP v2, mục 2):
- Bất biến với từ mã phát (chỉ dùng |LLR|, thống kê frame, độ tin cậy GA, chỉ số vị trí).
- Chỉ dùng phép toán thân thiện fixed-point về sau (log1p có thể thay bằng LUT).
- C ứng viên = C vị trí có |decision LLR| nhỏ nhất (thứ tự tăng dần)
  => baseline SC-Flip cổ điển chính là "xếp hạng đồng nhất" trên danh sách này.

Mỗi ứng viên 8 đặc trưng:
  0 |llr| chuẩn hóa theo mean frame     4 hạng info-order tương đối (vị trí/Kt)
  1 log1p(|llr|)                        5 log1p(mean |llr| frame)   [frame]
  2 độ tin cậy GA (log, chuẩn hóa)      6 log1p(min |llr| frame)    [frame]
  3 hạng |llr| tương đối (r/C)          7 tỷ lệ vị trí có |llr|<1   [frame]
"""
from __future__ import annotations

import numpy as np

D_FEAT = 8


def build_candidates(dllr_info_abs: np.ndarray, C: int):
    """dllr_info_abs: (F, Kt) |decision LLR| tại các vị trí thông tin.

    Trả về cand (F, C) chỉ số info-rank, xếp theo |LLR| TĂNG dần
    (cand[:, 0] = ứng viên đáng ngờ nhất theo heuristic cổ điển).
    """
    order = np.argsort(dllr_info_abs, axis=1, kind="stable")
    return order[:, :C]


def build_features(dllr_info_abs: np.ndarray, cand: np.ndarray,
                   ga_means_info: np.ndarray) -> np.ndarray:
    """Trả về X (F, C, 8) float32."""
    F, Kt = dllr_info_abs.shape
    C = cand.shape[1]
    a_cand = np.take_along_axis(dllr_info_abs, cand, axis=1)      # (F, C)
    mean_a = dllr_info_abs.mean(axis=1, keepdims=True)            # (F, 1)
    min_a = dllr_info_abs.min(axis=1, keepdims=True)
    frac_low = (dllr_info_abs < 1.0).mean(axis=1, keepdims=True)
    ga = np.log(np.maximum(ga_means_info, 1e-6))
    ga = (ga - ga.min()) / max(ga.max() - ga.min(), 1e-9)         # (Kt,)
    X = np.empty((F, C, D_FEAT), dtype=np.float32)
    X[:, :, 0] = a_cand / np.maximum(mean_a, 1e-6)
    X[:, :, 1] = np.log1p(a_cand)
    X[:, :, 2] = ga[cand]
    X[:, :, 3] = (np.arange(C, dtype=np.float32) / C)[None, :]
    X[:, :, 4] = cand.astype(np.float32) / Kt
    X[:, :, 5] = np.log1p(mean_a)
    X[:, :, 6] = np.log1p(min_a)
    X[:, :, 7] = frac_low
    return X


def label_in_candidates(cand: np.ndarray, first_err_rank: np.ndarray) -> np.ndarray:
    """Nhãn: chỉ số của lỗi-đầu-tiên trong danh sách ứng viên; -1 nếu ngoài top-C."""
    match = cand == first_err_rank[:, None]
    y = np.where(match.any(axis=1), np.argmax(match, axis=1), -1)
    return y.astype(np.int16)


# ---------------------------------------------------------------------------
# v2 (C12): vá trần cấu trúc của v1b — không gian ứng viên hợp nhất |Λ| ∪ DSCF
# ---------------------------------------------------------------------------

D_FEAT_V2 = 10


def build_candidates_v2(dllr_info_abs: np.ndarray, C: int = 32,
                        n_dscf: int = 8, alpha: float = 0.3,
                        dscf_values: np.ndarray | None = None,
                        dscf_order_values: np.ndarray | None = None) -> np.ndarray:
    """Ứng viên hợp nhất: top-(C−n_dscf) theo |Λ| ∪ top-n_dscf theo DSCF,
    bù đủ C bằng các vị trí |Λ| nhỏ kế tiếp, rồi SẮP LẠI theo |Λ| tăng dần
    (giữ ngữ nghĩa đặc trưng 3 = hạng |Λ| trong danh sách).

    Bất biến bảo đảm: top-n_dscf của DSCF ⊆ ứng viên ⇒ với T ≤ n_dscf, không
    gian đề xuất của NN BAO không gian đề xuất DSCF — NN chỉ có thể thua vì
    xếp hạng, không vì không với tới (khắc phục hạn chế C=16 của v1b, xem
    implementation-notes C12).
    """
    from .flip_metrics import dscf_metric
    a = dllr_info_abs
    F, Kt = a.shape
    C = min(C, Kt)
    order_ml = np.argsort(a, axis=1, kind="stable")
    ml_rank = np.argsort(order_ml, axis=1, kind="stable")
    if dscf_values is None:
        dscf_values = dscf_metric(a, alpha)
    if dscf_order_values is None:
        dscf_order_values = np.argsort(dscf_values, axis=1, kind="stable")
    order_ds = dscf_order_values
    mask = np.zeros((F, Kt), dtype=bool)
    np.put_along_axis(mask, order_ml[:, :max(C - n_dscf, 0)], True, axis=1)
    np.put_along_axis(mask, order_ds[:, :n_dscf], True, axis=1)
    # thành viên hợp nhất xếp trước (theo |Λ|), phần bù theo |Λ| kế tiếp
    eff = ml_rank - Kt * mask
    sel = np.argsort(eff, axis=1, kind="stable")[:, :C]
    a_sel = np.take_along_axis(a, sel, axis=1)
    return np.take_along_axis(sel, np.argsort(a_sel, axis=1, kind="stable"),
                              axis=1)


def build_features_v2(dllr_info_abs: np.ndarray, cand: np.ndarray,
                      ga_means_info: np.ndarray,
                      alpha: float = 0.3,
                      dscf_values: np.ndarray | None = None,
                      dscf_rank: np.ndarray | None = None) -> np.ndarray:
    """X (F, C, 10) float32 = 8 đặc trưng v1 + 2 đặc trưng DSCF:
      8 log1p(M_DSCF tại ứng viên)   9 hạng DSCF toàn cục / Kt
    Ghi chú deployment: g(x)=(1/α)ln(1+e^{−αx}) cần LUT/PWL khi fixed-point
    (chuẩn trong các thiết kế DSCF phần cứng); chỉ tính trên frame kích hoạt.
    """
    from .flip_metrics import dscf_metric
    F, Kt = dllr_info_abs.shape
    C = cand.shape[1]
    M = (dscf_metric(dllr_info_abs, alpha) if dscf_values is None
         else dscf_values)                                     # (F, Kt)
    if dscf_rank is None:
        order = np.argsort(M, axis=1, kind="stable")
        ds_rank = np.empty_like(order)
        np.put_along_axis(ds_rank, order,
                          np.broadcast_to(np.arange(Kt), order.shape), axis=1)
    else:
        ds_rank = dscf_rank
    X = np.empty((F, C, D_FEAT_V2), dtype=np.float32)
    X[:, :, :D_FEAT] = build_features(dllr_info_abs, cand, ga_means_info)
    X[:, :, 8] = np.log1p(np.take_along_axis(M, cand, axis=1))
    X[:, :, 9] = np.take_along_axis(ds_rank, cand, axis=1) / Kt
    return X


def build_candidates_and_features_v2(dllr_info_abs: np.ndarray,
                                      ga_means_info: np.ndarray,
                                      C: int = 32, n_dscf: int = 8,
                                      alpha: float = 0.3):
    """Tạo candidate+feature v2 với đúng **một** lần tính DSCF metric.

    Trả về ``(cand, X)``. API hợp nhất khóa lỗi kế toán cũ: các caller trước
    đây gọi hai hàm riêng liên tiếp, khiến ``dscf_metric`` (K softplus) bị
    tính hai lần nhưng mô hình chi phí chỉ ghi một lần.
    """
    from .flip_metrics import dscf_metric
    a = np.asarray(dllr_info_abs)
    Kt = a.shape[1]
    metric = dscf_metric(a, alpha)
    order = np.argsort(metric, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order,
                      np.broadcast_to(np.arange(Kt), order.shape), axis=1)
    cand = build_candidates_v2(a, C, n_dscf, alpha,
                               dscf_values=metric,
                               dscf_order_values=order)
    X = build_features_v2(a, cand, ga_means_info, alpha,
                          dscf_values=metric, dscf_rank=rank)
    return cand, X

"""Loader cho dataset lỗi SC (GĐ4 → phục vụ GĐ5/6: failure detector +
correction mask predictor).

Nguyên tắc "không nặng": chỉ MATERIALIZE những gì không suy ra được;
các trường suy diễn (|L|, e, bit unpacked) do loader tính:
    |L|      = abs(llr_ch)                       (không lưu trùng)
    e        = u_hat_info XOR u_true_info        (unpack từ dạng packed)
Chính sách llr_ch: N=128 lưu cho MỌI frame; N=1024 chỉ lưu cho frame LỖI
(cột llr_ch_mask đánh dấu) — kiểm soát dung lượng, ghi trong dataset_description.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np


def _unpack(packed: np.ndarray, nbits: int) -> np.ndarray:
    return np.unpackbits(packed, axis=1)[:, :nbits].astype(np.uint8)


class SCErrorDataset:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        K = self.meta["K"]
        self.frame_error = z["frame_error"].astype(np.uint8)      # (F,)
        self.features = z["features"].astype(np.float32)          # (F, D)
        self.feature_names = list(self.meta["feature_names"])
        self.sample_weight = z["sample_weight"].astype(np.float32)
        self.frame_idx = z["frame_idx"]
        self.dec_llr_abs_info = z["dec_llr_abs_info"].astype(np.float32)  # (F, K) |Λ^SC|
        self.u_hat_info = _unpack(z["u_hat_info_packed"], K)
        self.u_true_info = _unpack(z["u_true_info_packed"], K)
        self.llr_ch = z["llr_ch"].astype(np.float32)              # (F_llr, N)
        self.llr_ch_mask = z["llr_ch_mask"].astype(bool)          # (F,) frame nào có llr_ch

    # ---------- trường suy diễn ----------
    @property
    def error_vector(self) -> np.ndarray:
        """e = u_hat XOR u_true trên information set: (F, K) uint8."""
        return self.u_hat_info ^ self.u_true_info

    @property
    def abs_llr_ch(self) -> np.ndarray:
        return np.abs(self.llr_ch)

    def consistency_check(self) -> None:
        e = self.error_vector
        lab = (e.any(axis=1)).astype(np.uint8)
        assert np.array_equal(lab, self.frame_error), \
            "MÂU THUẪN: frame_error != any(e)"
        assert self.llr_ch.shape[0] == int(self.llr_ch_mask.sum())

    def feature(self, name: str) -> np.ndarray:
        return self.features[:, self.feature_names.index(name)]


def load_split(root, N: int, K: int, snr: float, split: str) -> SCErrorDataset:
    p = pathlib.Path(root) / f"sc_errors_N{N}_K{K}_snr{snr:g}_{split}.npz"
    return SCErrorDataset(p)

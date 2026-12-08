"""Đặc trưng màu sắc: thống kê kênh màu RGB / HSV và biểu đồ tần suất màu.

Lá khỏe và lá bệnh khác nhau trước hết ở màu: vết bệnh làm giảm sắc xanh, tăng sắc
nâu - vàng và giảm độ bão hòa. Biểu đồ tần suất được chuẩn hóa về tổng bằng 1 để
không phụ thuộc kích thước ảnh.
"""

from __future__ import annotations

import cv2
import numpy as np

RGB_BINS = 32   # 256 mức / 32 ngăn = 8 mức mỗi ngăn
HUE_BINS = 18   # kênh H của OpenCV nằm trong [0, 179] -> 10 đơn vị mỗi ngăn
SAT_BINS = 16   # 256 mức / 16 ngăn = 16 mức mỗi ngăn
_HSV_SCALE = (179.0, 255.0, 255.0)


def _normalized_hist(values: np.ndarray, bins: int) -> np.ndarray:
    counts = np.bincount(values.ravel(), minlength=bins)[:bins]
    return counts / max(values.size, 1)


def color_features(image_bgr: np.ndarray) -> dict[str, float]:
    """Trả về 142 đặc trưng màu của một ảnh BGR ``uint8``."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    features: dict[str, float] = {}

    for i, channel in enumerate("RGB"):
        values = rgb[..., i].astype(np.float32) / 255.0
        features[f"mean_{channel}"] = float(values.mean())
        features[f"std_{channel}"] = float(values.std())
    for i, channel in enumerate("HSV"):
        values = hsv[..., i].astype(np.float32) / _HSV_SCALE[i]
        features[f"mean_{channel}"] = float(values.mean())
        features[f"std_{channel}"] = float(values.std())

    for i, channel in enumerate("RGB"):
        hist = _normalized_hist(rgb[..., i] >> 3, RGB_BINS)
        for b, value in enumerate(hist):
            features[f"hist_{channel}_{b}"] = float(value)
    hue_hist = _normalized_hist(hsv[..., 0] // 10, HUE_BINS)
    for b, value in enumerate(hue_hist):
        features[f"hist_H_{b}"] = float(value)
    sat_hist = _normalized_hist(hsv[..., 1] >> 4, SAT_BINS)
    for b, value in enumerate(sat_hist):
        features[f"hist_S_{b}"] = float(value)
    return features

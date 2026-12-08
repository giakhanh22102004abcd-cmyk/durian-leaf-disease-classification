"""Đặc trưng hình dạng và đường biên: HOG, Canny, gradient và phép toán hình thái.

- **HOG** (Dalal & Triggs, 2005): biểu đồ hướng gradient trên lưới ô thô (ảnh xám
  128 x 128, ô 32 x 32, khối 2 x 2, 9 hướng -> 324 chiều). Lưới thô giữ số chiều vừa phải
  so với khoảng 2.000 ảnh huấn luyện.
- **Canny** (Canny, 1986): mật độ điểm biên - vết bệnh, mép lá cháy tạo thêm đường biên.
- **Gradient Sobel**: trung bình và độ lệch chuẩn của độ lớn gradient.
- **Hình thái học**: phần dư của phép mở (top-hat, chi tiết sáng nhỏ) và phép đóng
  (black-hat, chi tiết tối nhỏ) ở hai cỡ phần tử cấu trúc - đo lượng đốm nhỏ trên lá.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog

HOG_IMAGE_SIZE = 128
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (32, 32)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_DIM = 324  # (4 - 1) * (4 - 1) khối x (2 * 2) ô x 9 hướng

CANNY_LOW, CANNY_HIGH = 100, 200
MORPH_SMALL, MORPH_LARGE = 5, 15


def hog_vector(gray: np.ndarray) -> np.ndarray:
    """Vector HOG 324 chiều của ảnh xám."""
    small = cv2.resize(gray, (HOG_IMAGE_SIZE, HOG_IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return hog(
        small,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )


def canny_edges(gray: np.ndarray) -> np.ndarray:
    """Ảnh biên Canny sau khi làm mượt Gauss 5 x 5."""
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), CANNY_LOW, CANNY_HIGH)


def _kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def shape_features(image_bgr: np.ndarray, gray: np.ndarray) -> dict[str, float]:
    """Trả về 335 đặc trưng hình dạng - đường biên của một ảnh."""
    features: dict[str, float] = {}

    for b, value in enumerate(hog_vector(gray)):
        features[f"HOG_{b}"] = float(value)

    features["canny_edge_density"] = float((canny_edges(gray) > 0).mean())
    gray_float = gray.astype(np.float32) / 255.0
    grad_x = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    features["grad_magnitude_mean"] = float(magnitude.mean())
    features["grad_magnitude_std"] = float(magnitude.std())

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    small = _kernel(MORPH_SMALL)
    tophat = cv2.morphologyEx(rgb, cv2.MORPH_TOPHAT, small)
    blackhat = cv2.morphologyEx(rgb, cv2.MORPH_BLACKHAT, small)
    for i, channel in enumerate("RGB"):
        features[f"morph_tophat{MORPH_SMALL}_{channel}"] = float(tophat[..., i].mean() / 255.0)
        features[f"morph_blackhat{MORPH_SMALL}_{channel}"] = float(blackhat[..., i].mean() / 255.0)
    large = _kernel(MORPH_LARGE)
    features[f"morph_tophat{MORPH_LARGE}_gray"] = float(
        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, large).mean() / 255.0
    )
    features[f"morph_blackhat{MORPH_LARGE}_gray"] = float(
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, large).mean() / 255.0
    )
    return features

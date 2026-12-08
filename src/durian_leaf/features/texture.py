"""Đặc trưng kết cấu: Local Binary Pattern, 13 đặc trưng Haralick và thống kê GLCM.

- **LBP** (Ojala và cs., 2002): mẫu nhị phân cục bộ dạng "uniform", P = 8 điểm lân
  cận, bán kính R = 1 -> biểu đồ 10 ngăn, bất biến với xoay và thay đổi độ sáng đơn điệu.
- **Haralick** (Haralick và cs., 1973): 13 thống kê của ma trận đồng xuất hiện mức xám
  (GLCM) ở khoảng cách 1 pixel, lấy trung bình trên bốn hướng 0°, 45°, 90°, 135°.
- **GLCM đa khoảng cách**: contrast, dissimilarity, homogeneity, energy, correlation ở
  khoảng cách 2 và 4 pixel để mô tả kết cấu thô hơn (vết bệnh lớn).
"""

from __future__ import annotations

import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

LBP_POINTS = 8
LBP_RADIUS = 1
LBP_BINS = LBP_POINTS + 2

GLCM_LEVELS = 256
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
HARALICK_DISTANCE = 1
GLCM_DISTANCES = (2, 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")

HARALICK_NAMES = (
    "asm",                  # f1  - angular second moment (độ đồng nhất năng lượng)
    "contrast",             # f2
    "correlation",          # f3
    "variance",             # f4  - sum of squares: variance
    "idm",                  # f5  - inverse difference moment (homogeneity)
    "sum_average",          # f6
    "sum_variance",         # f7
    "sum_entropy",          # f8
    "entropy",              # f9
    "difference_variance",  # f10
    "difference_entropy",   # f11
    "imc1",                 # f12 - information measure of correlation 1
    "imc2",                 # f13 - information measure of correlation 2
)


def lbp_histogram(gray: np.ndarray) -> np.ndarray:
    """Biểu đồ LBP "uniform" 10 ngăn, chuẩn hóa về tổng bằng 1."""
    codes = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method="uniform")
    counts = np.bincount(codes.astype(np.int64).ravel(), minlength=LBP_BINS)[:LBP_BINS]
    return counts / codes.size


def _entropy(p: np.ndarray) -> float:
    positive = p[p > 0]
    return float(-(positive * np.log2(positive)).sum())


def haralick_from_glcm(p: np.ndarray) -> np.ndarray:
    """Tính 13 đặc trưng Haralick từ một GLCM đối xứng đã chuẩn hóa (tổng bằng 1).

    Mức xám được đánh số từ 0. Sum variance tính quanh sum average (bản đã sửa lỗi
    đánh máy của bài báo gốc). Difference variance là phương sai của phân phối
    ``p_{x-y}``.
    """
    n = p.shape[0]
    levels = np.arange(n, dtype=np.float64)
    i, j = np.meshgrid(levels, levels, indexing="ij")

    px, py = p.sum(axis=1), p.sum(axis=0)
    ux, uy = float(levels @ px), float(levels @ py)
    sx = float(np.sqrt(max((levels**2) @ px - ux**2, 0.0)))
    sy = float(np.sqrt(max((levels**2) @ py - uy**2, 0.0)))

    flat = p.ravel()
    sums = (i + j).astype(np.int64).ravel()
    diffs = np.abs(i - j).astype(np.int64).ravel()
    p_sum = np.bincount(sums, weights=flat, minlength=2 * n - 1)
    p_diff = np.bincount(diffs, weights=flat, minlength=n)
    k_sum = np.arange(2 * n - 1, dtype=np.float64)

    asm = float((flat**2).sum())
    contrast = float((levels**2) @ p_diff)
    correlation = 1.0 if sx == 0 or sy == 0 else float(((i * j * p).sum() - ux * uy) / (sx * sy))
    variance = float((((i - ux) ** 2) * p).sum())
    idm = float((p / (1.0 + (i - j) ** 2)).sum())
    sum_average = float(k_sum @ p_sum)
    sum_variance = float(((k_sum - sum_average) ** 2) @ p_sum)
    sum_entropy = _entropy(p_sum)
    entropy = _entropy(flat)
    diff_mean = float(levels @ p_diff)
    difference_variance = float(((levels - diff_mean) ** 2) @ p_diff)
    difference_entropy = _entropy(p_diff)

    hx, hy = _entropy(px), _entropy(py)
    outer = np.outer(px, py).ravel()
    nonzero = outer > 0
    hxy1 = float(-(flat[nonzero] * np.log2(outer[nonzero])).sum())
    hxy2 = _entropy(outer)
    h_max = max(hx, hy)
    imc1 = (entropy - hxy1) / h_max if h_max > 0 else 0.0
    imc2 = float(np.sqrt(max(0.0, 1.0 - np.exp(-2.0 * (hxy2 - entropy)))))

    return np.array(
        [asm, contrast, correlation, variance, idm, sum_average, sum_variance, sum_entropy,
         entropy, difference_variance, difference_entropy, imc1, imc2],
        dtype=np.float64,
    )


def texture_features(gray: np.ndarray) -> dict[str, float]:
    """Trả về 33 đặc trưng kết cấu của một ảnh xám ``uint8``."""
    features: dict[str, float] = {}

    for b, value in enumerate(lbp_histogram(gray)):
        features[f"LBP_{b}"] = float(value)

    distances = (HARALICK_DISTANCE, *GLCM_DISTANCES)
    glcm = graycomatrix(
        gray, distances=distances, angles=GLCM_ANGLES, levels=GLCM_LEVELS, symmetric=True, normed=True
    )
    haralick = np.mean(
        [haralick_from_glcm(glcm[:, :, 0, a]) for a in range(len(GLCM_ANGLES))], axis=0
    )
    for name, value in zip(HARALICK_NAMES, haralick):
        features[f"Haralick_{name}"] = float(value)

    coarse = glcm[:, :, 1:, :]
    for prop in GLCM_PROPS:
        per_distance = graycoprops(coarse, prop).mean(axis=1)
        for distance, value in zip(GLCM_DISTANCES, per_distance):
            features[f"GLCM_d{distance}_{prop}"] = float(value)
    return features

"""Đặc trưng điểm đặc trưng cục bộ: ORB và SIFT.

Mỗi ảnh có số điểm đặc trưng khác nhau, nên các mô tả cục bộ được gộp thành vector
độ dài cố định bằng cách lấy trung bình mô tả (mean pooling), kèm số điểm phát hiện được.

- **ORB** (Rublee và cs., 2011): mô tả nhị phân 32 byte, tối đa 1.000 điểm.
- **SIFT** (Lowe, 2004): mô tả 128 chiều, lấy mọi điểm phát hiện được.
"""

from __future__ import annotations

import cv2
import numpy as np

ORB_MAX_KEYPOINTS = 1000
ORB_DESCRIPTOR_SIZE = 32
SIFT_DESCRIPTOR_SIZE = 128

_detectors: dict[str, object] = {}


def get_orb():
    """Bộ phát hiện ORB dùng chung trong một tiến trình."""
    if "orb" not in _detectors:
        _detectors["orb"] = cv2.ORB_create(nfeatures=ORB_MAX_KEYPOINTS)
    return _detectors["orb"]


def get_sift():
    """Bộ phát hiện SIFT dùng chung trong một tiến trình."""
    if "sift" not in _detectors:
        _detectors["sift"] = cv2.SIFT_create()
    return _detectors["sift"]


def keypoint_features(gray: np.ndarray) -> dict[str, float]:
    """Trả về 164 đặc trưng điểm đặc trưng của một ảnh xám ``uint8``."""
    features: dict[str, float] = {}

    keypoints, descriptors = get_orb().detectAndCompute(gray, None)
    features["ORB_kp"] = float(len(keypoints))
    features["ORB_response_mean"] = float(np.mean([k.response for k in keypoints])) if keypoints else 0.0
    orb_mean = (
        descriptors.astype(np.float32).mean(axis=0) / 255.0
        if descriptors is not None and len(descriptors)
        else np.zeros(ORB_DESCRIPTOR_SIZE, dtype=np.float32)
    )
    for i, value in enumerate(orb_mean):
        features[f"ORB_desc_mean_{i}"] = float(value)

    keypoints, descriptors = get_sift().detectAndCompute(gray, None)
    features["SIFT_kp"] = float(len(keypoints))
    features["SIFT_size_mean"] = float(np.mean([k.size for k in keypoints])) if keypoints else 0.0
    sift_mean = (
        descriptors.mean(axis=0) / 255.0
        if descriptors is not None and len(descriptors)
        else np.zeros(SIFT_DESCRIPTOR_SIZE, dtype=np.float32)
    )
    for i, value in enumerate(sift_mean):
        features[f"SIFT_desc_mean_{i}"] = float(value)
    return features

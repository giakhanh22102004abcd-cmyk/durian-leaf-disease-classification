"""Ghép bốn nhóm đặc trưng thủ công thành một vector 674 chiều và trích xuất cho cả bộ dữ liệu.

Thứ tự đặc trưng là cố định (màu -> kết cấu -> hình dạng -> điểm đặc trưng) và được đặt tên, nên mỗi cột đều
truy ngược được về ý nghĩa của nó. Đây là cách biểu diễn ảnh của phiên bản 1, giữ lại làm mốc so sánh.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .. import config
from .color import color_features
from .keypoints import keypoint_features
from .shape import shape_features
from .texture import texture_features

FEATURE_VERSION = "1.0"


def read_image(path: Path | str) -> np.ndarray:
    """Đọc ảnh thành mảng BGR ``uint8``; hoạt động với đường dẫn Unicode."""
    buffer = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ValueError(f"Không giải mã được ảnh: {path}")
    return image


def standardize_image(image: np.ndarray, size: int = config.HANDCRAFTED_IMAGE_SIZE) -> np.ndarray:
    """Cắt vuông ở giữa rồi đổi về ``size x size``."""
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = image[top : top + side, left : left + side]
    if side == size:
        return square
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(square, (size, size), interpolation=interpolation)

# Nhóm đặc trưng -> các tiền tố tên cột thuộc nhóm đó.
GROUP_PREFIXES: dict[str, tuple[str, ...]] = {
    "color": ("mean_", "std_", "hist_"),
    "texture": ("LBP_", "Haralick_", "GLCM_"),
    "shape": ("HOG_", "canny_", "grad_", "morph_"),
    "keypoints": ("ORB_", "SIFT_"),
}
GROUP_LABELS_VI: dict[str, str] = {
    "color": "Màu sắc",
    "texture": "Kết cấu",
    "shape": "Hình dạng và đường biên",
    "keypoints": "Điểm đặc trưng",
}


def extract_features(image_bgr: np.ndarray) -> dict[str, float]:
    """Trích xuất toàn bộ đặc trưng của một ảnh BGR, trả về ``{tên: giá trị}`` có thứ tự."""
    image = standardize_image(image_bgr)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features: dict[str, float] = {}
    features.update(color_features(image))
    features.update(texture_features(gray))
    features.update(shape_features(image, gray))
    features.update(keypoint_features(gray))
    return features


@lru_cache(maxsize=1)
def feature_names() -> tuple[str, ...]:
    """Tên các đặc trưng theo đúng thứ tự cột của ma trận đặc trưng."""
    probe = np.zeros((config.HANDCRAFTED_IMAGE_SIZE, config.HANDCRAFTED_IMAGE_SIZE, 3), dtype=np.uint8)
    return tuple(extract_features(probe).keys())


def feature_group(name: str) -> str:
    """Nhóm (``color`` / ``texture`` / ``shape`` / ``keypoints``) của một đặc trưng."""
    for group, prefixes in GROUP_PREFIXES.items():
        if name.startswith(prefixes):
            return group
    raise KeyError(f"Đặc trưng không thuộc nhóm nào: {name}")


def group_mask(names: tuple[str, ...] | list[str], groups: tuple[str, ...] | list[str]) -> np.ndarray:
    """Mặt nạ boolean chọn các cột thuộc những nhóm trong ``groups``."""
    wanted = set(groups)
    return np.array([feature_group(name) in wanted for name in names])


def _extract_path(path: str) -> np.ndarray:
    cv2.setNumThreads(1)  # mỗi tiến trình con chỉ dùng một luồng OpenCV
    return np.fromiter(extract_features(read_image(path)).values(), dtype=np.float32)


def extract_matrix(paths: list[Path | str], n_jobs: int = -1, verbose: int = 0) -> np.ndarray:
    """Trích xuất đặc trưng song song cho danh sách ảnh -> ma trận ``(n_ảnh, n_đặc_trưng)``."""
    rows = Parallel(n_jobs=n_jobs, verbose=verbose, batch_size=8)(
        delayed(_extract_path)(str(path)) for path in paths
    )
    return np.vstack(rows)


def _cache_key(index: pd.DataFrame) -> str:
    digest = hashlib.sha1(FEATURE_VERSION.encode())
    for path, md5 in zip(index["path"], index["md5"]):
        digest.update(f"{path}:{md5}\n".encode())
    return digest.hexdigest()


def load_or_compute(
    index: pd.DataFrame,
    dataset_dir: Path | str = config.RAW_DIR,
    cache_path: Path | str = config.PROCESSED_DIR / "handcrafted_leaf_v5.npz",
    n_jobs: int = -1,
    verbose: int = 0,
) -> np.ndarray:
    """Đọc ma trận đặc trưng từ bộ đệm nếu còn khớp với ``index``; nếu không thì tính lại.

    Bộ đệm bị vô hiệu khi danh sách ảnh, nội dung ảnh hoặc ``FEATURE_VERSION`` thay đổi.
    """
    cache_path = Path(cache_path)
    key = _cache_key(index)
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached["key"]) == key and tuple(cached["names"]) == feature_names():
            return cached["X"]
    paths = [Path(dataset_dir) / relative for relative in index["path"]]
    matrix = extract_matrix(paths, n_jobs=n_jobs, verbose=verbose)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=matrix, names=np.array(feature_names()), key=np.array(key))
    return matrix

"""Chỉ mục thống nhất của hai bộ dữ liệu, gom nhóm ảnh gần trùng và chia tập theo nhóm.

Ba việc mô-đun này bảo đảm, theo thứ tự:

1. **Chỉ mục**: mỗi ảnh một dòng - đường dẫn, nguồn, nhãn thống nhất, mã băm nội dung (MD5) và mã băm cảm
   nhận (dHash 64 bit).
2. **Nhóm ảnh gần trùng**: trong cùng một nguồn, hai ảnh trùng MD5, hoặc có dHash lệch nhau không quá
   ``NEAR_DUP_BITS`` bit, thuộc cùng một nhóm (hợp - tìm). Cùng một chiếc lá chụp nhiều lần, hoặc một ảnh
   được lưu lại với mức nén khác, vì thế không bao giờ nằm ở hai phía của một phép chia.
3. **Chia tập theo nhóm, phân tầng theo lớp, riêng từng nguồn**: trong mỗi nguồn, 20% nhóm làm tập kiểm thử
   (chỉ dùng một lần ở cuối), 80% còn lại chia 5 fold để chọn mô hình. Chia riêng từng nguồn để mỗi nguồn có
   đúng tỉ lệ kiểm thử như nhau và để phép chia của một nguồn không đổi khi thêm nguồn khác. Mọi phép chia là
   tất định theo ``seed``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .. import config
from . import taxonomy

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
NEAR_DUP_BITS = 6          # ngưỡng Hamming trên dHash 64 bit để coi là gần trùng
CACHE_SIZE = 320           # cạnh ảnh trong bộ đệm huấn luyện
N_FOLDS = 5
TEST_FOLDS = 5             # 1/5 số nhóm làm tập kiểm thử

LEAF_DIR = config.RAW_DIR / "Durian_Leaf_Diseases_v5"
FIELD_DIR = config.RAW_DIR / "Durian_Ten_Diseases_VinhLong"
DEEP_DIR = config.PROCESSED_DIR / "deep"
INDEX_PATH = DEEP_DIR / "unified_index.csv"
CACHE_PATH = DEEP_DIR / f"images_{CACHE_SIZE}.npy"


def read_rgb(path: Path | str) -> np.ndarray:
    """Đọc ảnh thành RGB ``uint8`` (an toàn với đường dẫn Unicode); ảnh có kênh alpha được bỏ alpha."""
    buffer = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ValueError(f"Không giải mã được ảnh: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_square(image: np.ndarray, size: int) -> np.ndarray:
    """Đưa ảnh về ``size x size`` bằng cách co cả hai chiều (giữ toàn bộ nội dung, chấp nhận méo tỉ lệ).

    Ảnh ngoài vườn có vết bệnh ở bất kỳ đâu trong khung hình nên không cắt bỏ phần nào. Cùng một phép biến
    đổi được dùng lúc huấn luyện và lúc suy luận trong ứng dụng.
    """
    height, width = image.shape[:2]
    interpolation = cv2.INTER_AREA if max(height, width) > size else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=interpolation)


def dhash64(image_rgb: np.ndarray) -> np.uint64:
    """Mã băm khác biệt (difference hash) 64 bit: so sánh độ sáng của các ô kề nhau trên lưới 9 x 8."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def _scan_leaf(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if len(relative.parts) != 3 or relative.parts[1] not in taxonomy.LEAF_FOLDER_TO_KEY:
            continue
        rows.append(
            {
                "path": path.relative_to(config.RAW_DIR).as_posix(),
                "source": taxonomy.SOURCE_LEAF,
                "orig_label": relative.parts[1],
                "orig_split": relative.parts[0],
                "label": taxonomy.LEAF_FOLDER_TO_KEY[relative.parts[1]],
            }
        )
    return rows


def _scan_field(root: Path) -> list[dict]:
    """Bộ Vĩnh Long: ``<Train|Validation|Test>/<lớp>/<tên>``; lớp so khớp theo ``taxonomy.FIELD_KEYWORDS``.

    Ảnh đã được thu nhỏ lúc giải nén; MD5 và kích thước của tệp gốc đọc từ ``manifest.csv`` (xem ``prepare``).
    """
    manifest_path = root / "manifest.csv"
    manifest = pd.read_csv(manifest_path).set_index("path") if manifest_path.exists() else None
    rows = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if len(relative.parts) < 3:
            continue
        folder, split = relative.parts[-2], relative.parts[-3]
        key = taxonomy.field_folder_to_key(folder)
        if key is None:
            continue
        row = {
            "path": path.relative_to(config.RAW_DIR).as_posix(),
            "source": taxonomy.SOURCE_FIELD,
            "orig_label": folder,
            "orig_split": split.lower(),
            "label": key,
        }
        if manifest is not None and relative.as_posix() in manifest.index:
            original = manifest.loc[relative.as_posix()]
            row.update(md5=original["md5_original"], width=int(original["width_original"]),
                       height=int(original["height_original"]))
        rows.append(row)
    return rows


def _union_find_groups(md5: np.ndarray, hashes: np.ndarray, max_bits: int) -> np.ndarray:
    """Nhóm các ảnh trùng MD5 hoặc có dHash cách nhau không quá ``max_bits`` bit."""
    n = len(hashes)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    first_seen: dict[str, int] = {}
    for i, digest in enumerate(md5):
        if digest in first_seen:
            union(i, first_seen[digest])
        else:
            first_seen[digest] = i
    # Khoảng cách Hamming theo từng khối để không cấp phát ma trận n x n x 8 một lần.
    as_bytes = hashes.view(np.uint8).reshape(n, 8)
    popcount = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)
    for start in range(0, n, 512):
        block = as_bytes[start : start + 512]
        distance = popcount[block[:, None, :] ^ as_bytes[None, :, :]].sum(axis=2)
        rows, cols = np.nonzero(distance <= max_bits)
        for r, c in zip(rows + start, cols):
            if r < c:
                union(int(r), int(c))
    roots = np.array([find(i) for i in range(n)])
    _, groups = np.unique(roots, return_inverse=True)
    return groups


def build_index(leaf_dir: Path = LEAF_DIR, field_dir: Path = FIELD_DIR, verbose: bool = True) -> pd.DataFrame:
    """Quét hai bộ dữ liệu, băm từng ảnh, gom nhóm gần trùng và loại ảnh có nhãn mâu thuẫn."""
    rows = _scan_leaf(leaf_dir) if leaf_dir.is_dir() else []
    rows += _scan_field(field_dir) if field_dir.is_dir() else []
    if not rows:
        raise FileNotFoundError(f"Không tìm thấy ảnh trong {leaf_dir} hoặc {field_dir}")
    index = pd.DataFrame(rows)
    for column in ("md5", "width", "height"):
        if column not in index:
            index[column] = None
    # MD5 và kích thước: lấy của tệp gốc nếu bước giải nén đã ghi lại, nếu không thì tính trên tệp đang có.
    md5, hashes, widths, heights = [], [], [], []
    for i, (relative, known_md5, known_width, known_height) in enumerate(
        zip(index["path"], index["md5"], index["width"], index["height"])
    ):
        path = config.RAW_DIR / relative
        image = read_rgb(path)
        known = isinstance(known_md5, str)
        md5.append(known_md5 if known else hashlib.md5(path.read_bytes()).hexdigest())
        widths.append(int(known_width) if known else image.shape[1])
        heights.append(int(known_height) if known else image.shape[0])
        hashes.append(dhash64(image))
        if verbose and (i + 1) % 1000 == 0:
            print(f"   đã băm {i + 1}/{len(index)} ảnh", flush=True)
    index["md5"] = md5
    index["dhash"] = [f"{int(h):016x}" for h in hashes]
    index["width"], index["height"] = widths, heights
    # Gom nhóm riêng từng nguồn; mã nhóm được cộng dồn để không trùng nhau giữa hai nguồn.
    index["group"] = -1
    offset = 0
    hash_array, md5_array = np.array(hashes, dtype=np.uint64), np.array(md5)
    for source in index["source"].unique():
        rows = np.flatnonzero((index["source"] == source).to_numpy())
        groups = _union_find_groups(md5_array[rows], hash_array[rows], NEAR_DUP_BITS)
        index.loc[index.index[rows], "group"] = groups + offset
        offset += int(groups.max()) + 1

    # Trạng thái: trong một nhóm trùng MD5 chỉ giữ một bản; nhóm gần trùng mang nhiều nhãn bị loại hẳn.
    index["status"] = "keep"
    for _, group in index.groupby("group"):
        if group["label"].nunique() > 1:
            index.loc[group.index, "status"] = "drop_label_conflict"
    kept = index["status"] == "keep"
    duplicated = index.loc[kept].duplicated(subset="md5", keep="first")
    index.loc[duplicated.index[duplicated], "status"] = "drop_exact_duplicate"
    return index


def assign_splits(index: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Thêm cột ``split`` (``dev`` / ``test``) và ``fold`` (0..4 cho ``dev``, -1 cho ``test`` và ảnh bị loại)."""
    index = index.copy()
    index["split"], index["fold"] = "dropped", -1
    for source in index["source"].unique():
        kept = index.index[(index["status"] == "keep") & (index["source"] == source)].to_numpy()
        labels = index.loc[kept, "label"].to_numpy()
        groups = index.loc[kept, "group"].to_numpy()
        outer = StratifiedGroupKFold(n_splits=TEST_FOLDS, shuffle=True, random_state=seed)
        dev_pos, test_pos = next(outer.split(kept, labels, groups))
        index.loc[kept[test_pos], "split"] = "test"
        index.loc[kept[dev_pos], "split"] = "dev"
        inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed + 1)
        dev = kept[dev_pos]
        for fold, (_, val_pos) in enumerate(inner.split(dev, labels[dev_pos], groups[dev_pos])):
            index.loc[dev[val_pos], "fold"] = fold
    return index


def load_index(refresh: bool = False) -> pd.DataFrame:
    """Chỉ mục thống nhất đã chia tập; dựng lại nếu chưa có hoặc ``refresh=True``."""
    if INDEX_PATH.exists() and not refresh:
        return pd.read_csv(INDEX_PATH, encoding="utf-8", dtype={"orig_split": str, "dhash": str}).fillna(
            {"orig_split": ""}
        )
    index = assign_splits(build_index())
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(INDEX_PATH, index=False, encoding="utf-8")
    return index


def usable(index: pd.DataFrame) -> pd.DataFrame:
    """Các ảnh được dùng (``dev`` + ``test``), giữ nguyên chỉ số dòng của chỉ mục đầy đủ."""
    return index.loc[index["status"] == "keep"]


def load_cache(index: pd.DataFrame, refresh: bool = False, verbose: bool = True) -> np.ndarray:
    """Mảng ``uint8`` ``[N, S, S, 3]`` (RGB) của **mọi dòng** trong chỉ mục, ánh xạ từ đĩa.

    Dòng thứ ``i`` của mảng là ảnh ở dòng ``i`` của chỉ mục, nên các bước sau chỉ cần lấy theo chỉ số.
    """
    shape = (len(index), CACHE_SIZE, CACHE_SIZE, 3)
    if CACHE_PATH.exists() and not refresh:
        cache = np.load(CACHE_PATH, mmap_mode="r")
        if cache.shape == shape:
            return cache
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(CACHE_PATH, mode="w+", dtype=np.uint8, shape=shape)
    for i, relative in enumerate(index["path"]):
        cache[i] = to_square(read_rgb(config.RAW_DIR / relative), CACHE_SIZE)
        if verbose and (i + 1) % 1000 == 0:
            print(f"   đã đệm {i + 1}/{len(index)} ảnh", flush=True)
    cache.flush()
    return np.load(CACHE_PATH, mmap_mode="r")


def labels_array(index: pd.DataFrame) -> np.ndarray:
    return index["label"].map(taxonomy.CLASS_INDEX).to_numpy()

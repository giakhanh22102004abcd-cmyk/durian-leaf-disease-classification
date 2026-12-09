"""Các bộ ảnh thêm ngoài bản 2: đo mô hình ở vườn nó chưa từng thấy, rồi học thêm từ đó.

Hai bộ đang dùng (``SOURCES``):

- **DurianLDD** - xem dưới đây.
- **VNDurLeaf** (Kaggle nguynphancminh/durianleafsubset2, Apache 2.0): 2.134 ảnh lá **hái rời, đặt trên nền
  trơn** (giấy trắng, nền xanh, gạch đỏ), sáu lớp như bộ Mendeley. Một phần ảnh là bản xoay / lật của cùng một
  ảnh, nên gom nhóm gần trùng bằng đặc trưng DINOv2 (``EMB_DUP_COS``), không chỉ bằng dHash: với lá nằm giữa nền
  trơn, dHash báo trùng nhầm (các cặp dHash lệch <= 6 bit với ảnh Vĩnh Long có cosine trung vị 0,06).

DurianLDD (Nguyen-Tat & Nong, *Displays* 2026, CC BY 4.0) gồm 4.437 ảnh lá chụp ngay trên cây bằng điện thoại
ở các vườn vùng Đông Nam Bộ, do một nhóm khác thu thập, hai chuyên gia gán nhãn độc lập. Năm lớp: bốn lớp trùng
với bộ lá Mendeley (lá khỏe, đốm rong, cháy lá, đốm Phomopsis) và một lớp mới, rầy phấn (*Allocaridara
malayensis*). Ảnh đã được tác giả thu về 224 x 224 và chia ngẫu nhiên 7:1:2.

Việc của mô-đun này:

- **Chỉ mục riêng** (``external_durianldd.csv``), không đụng vào chỉ mục và phép chia của bản 2, để số liệu
  cũ vẫn tái lập được.
- **Loại ảnh trùng với dữ liệu cũ**: 121 ảnh cháy lá của DurianLDD là ảnh của bộ Mendeley (dHash lệch không
  quá ``NEAR_DUP_BITS`` bit), một số nằm trong tập kiểm thử bản 2. Mọi ảnh gần trùng với bất kỳ ảnh nào của
  chỉ mục cũ đều bị loại, nếu không sẽ rò tập kiểm thử vào huấn luyện.
- **Chia theo nhóm**: giữ phép chia train / val / test của tác giả, nhưng một nhóm ảnh gần trùng có ảnh
  trong tập test thì cả nhóm về test (tác giả chia ngẫu nhiên từng ảnh, có 3 cặp gần trùng nằm hai bên).
- **Bộ đệm 320 px** riêng, cùng phép ``to_square`` với ứng dụng (ảnh 224 px được phóng lên bằng nội suy
  bậc ba, đúng như khi nhà vườn gửi ảnh nhỏ).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from . import data, prepare, taxonomy

EMB_DUP_COS = 0.975        # cosine DINOv2 từ mức này: cùng một ảnh (bản lật, xoay, nén lại). Cặp trùng thật
                           # DurianLDD - Mendeley: 5% thấp nhất 0,975, trung vị 0,984.
EMB_HASH_COS = 0.90        # dHash lệch <= NEAR_DUP_BITS chỉ được tính là trùng khi cosine cũng từ mức này
EMB_NAME = "dinov2_vits14"

SOURCE = "durianldd"
DATASET = prepare.Dataset(
    key=SOURCE,
    title="Durian Leaf Disease Dataset (DurianLDD)",
    doi="10.1016/j.displa.2026.103451",
    page="https://www.kaggle.com/datasets/cthng123/durian-leaf-disease-dataset",
    url="https://www.kaggle.com/api/v1/datasets/download/cthng123/durian-leaf-disease-dataset",
    zip_name="DurianLDD.zip",
    size=49_978_937,
    sha256="d90b6f9d856d3f48016d78a205bc028d113e848fce1e07a072d1fe03ae0ce3bd",
)
RAW_DIR = config.RAW_DIR / "DurianLDD"
INDEX_PATH = data.DEEP_DIR / "external_durianldd.csv"
CACHE_PATH = data.DEEP_DIR / f"images_{data.CACHE_SIZE}_durianldd.npy"

FOLDER_TO_KEY: dict[str, str] = {
    "HEALTHY_LEAF": "healthy",
    "ALGAL_LEAF_SPOT": "algal_spot",
    "LEAF_BLIGHT": "leaf_blight",
    "PHOMOPSIS_LEAF_SPOT": "phomopsis_spot",
    "ALLOCARIDARA_ATTACK": "psyllid",
}
SHARED_KEYS: tuple[str, ...] = ("healthy", "algal_spot", "leaf_blight", "phomopsis_spot")


@dataclass(frozen=True)
class Source:
    key: str
    name_vi: str
    dataset: prepare.Dataset
    folder_to_key: dict
    resized: bool                       # True: giải nén bằng ``extract_field`` (thu nhỏ, có manifest MD5 gốc)

    @property
    def raw_dir(self) -> Path:
        return config.RAW_DIR / self.dataset.zip_name.removesuffix(".zip")

    @property
    def index_path(self) -> Path:
        return data.DEEP_DIR / f"external_{self.key}.csv"

    @property
    def cache_path(self) -> Path:
        return data.DEEP_DIR / f"images_{data.CACHE_SIZE}_{self.key}.npy"

    @property
    def emb_path(self) -> Path:
        return data.DEEP_DIR / f"emb_{EMB_NAME}_{self.key}.npy"


VNDURLEAF = prepare.Dataset(
    key="vndurleaf",
    title="VNDurLeaf - A High-Quality Dataset for Durian Leaf Disease Detection and Classification",
    doi="",
    page="https://www.kaggle.com/datasets/nguynphancminh/durianleafsubset2",
    url="https://www.kaggle.com/api/v1/datasets/download/nguynphancminh/durianleafsubset2",
    zip_name="VNDurLeaf.zip",
    size=897_366_466,
    sha256="a0d5a559d48e0885468eb032a9bedb80cf3e338d1e2f115151a6db0051f25d87",
    license="Apache 2.0",
)
SOURCES: dict[str, Source] = {
    SOURCE: Source(SOURCE, "Ảnh lá trên cây, vườn Đông Nam Bộ (DurianLDD)", DATASET, FOLDER_TO_KEY, False),
    "vndurleaf": Source("vndurleaf", "Lá hái đặt trên nền trơn (VNDurLeaf)", VNDURLEAF,
                        dict(taxonomy.LEAF_FOLDER_TO_KEY), True),
}


def _popcount(values: np.ndarray) -> np.ndarray:
    return np.unpackbits(values.view(np.uint8).reshape(*values.shape, 8), axis=-1).sum(-1)


def nearest_distance(hashes: np.ndarray, reference: np.ndarray, block: int = 256) -> np.ndarray:
    """Khoảng cách Hamming nhỏ nhất từ mỗi dHash trong ``hashes`` tới một dHash bất kỳ của ``reference``."""
    return np.concatenate([
        _popcount(hashes[start : start + block, None] ^ reference[None, :]).min(axis=1)
        for start in range(0, len(hashes), block)
    ])


def _scan(src: Source, verbose: bool) -> pd.DataFrame:
    """Mọi ảnh ``<split>/<thư mục lớp>/<tên>`` của một nguồn, với MD5 (của tệp gốc nếu có manifest) và dHash."""
    manifest = {}
    if src.resized and (src.raw_dir / "manifest.csv").exists():
        manifest = pd.read_csv(src.raw_dir / "manifest.csv").set_index("path")["md5_original"].to_dict()
    aliases = {"valid": "val", "validation": "val"}
    rows = []
    for path in sorted(src.raw_dir.rglob("*")):
        relative = path.relative_to(src.raw_dir)
        if path.suffix.lower() not in data.IMAGE_SUFFIXES or len(relative.parts) != 3:
            continue
        split, folder = relative.parts[0].lower(), relative.parts[1]
        split = aliases.get(split, split)
        if folder not in src.folder_to_key or split not in ("train", "val", "test"):
            continue
        image = data.read_rgb(path)
        md5 = manifest.get(relative.as_posix()) or hashlib.md5(path.read_bytes()).hexdigest()
        rows.append({
            "path": path.relative_to(config.RAW_DIR).as_posix(), "source": src.key, "orig_label": folder,
            "orig_split": split, "label": src.folder_to_key[folder], "md5": md5,
            "width": image.shape[1], "height": image.shape[0], "dhash": f"{int(data.dhash64(image)):016x}",
        })
        if verbose and len(rows) % 1000 == 0:
            print(f"   đã băm {len(rows)} ảnh {src.key}", flush=True)
    if not rows:
        raise FileNotFoundError(f"Không tìm thấy ảnh trong {src.raw_dir}")
    return pd.DataFrame(rows)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _groups(md5: np.ndarray, hashes: np.ndarray, emb: np.ndarray | None) -> np.ndarray:
    """Nhóm gần trùng: cùng MD5, hoặc dHash lệch <= NEAR_DUP_BITS (và cosine >= EMB_HASH_COS khi có đặc trưng),
    hoặc cosine >= EMB_DUP_COS."""
    if emb is None:
        return data._union_find_groups(md5, hashes, data.NEAR_DUP_BITS)
    n = len(md5)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, n, 512):
        cos = emb[start : start + 512] @ emb.T
        bits = _popcount(hashes[start : start + 512, None] ^ hashes[None, :])
        same = (cos >= EMB_DUP_COS) | ((bits <= data.NEAR_DUP_BITS) & (cos >= EMB_HASH_COS))
        for r, c in zip(*np.nonzero(same)):
            if r + start < c:
                parent[find(int(r + start))] = find(int(c))
    for _, rows in pd.Series(range(n)).groupby(md5):
        for i in rows.to_numpy()[1:]:
            parent[find(int(i))] = find(int(rows.iloc[0]))
    _, groups = np.unique([find(i) for i in range(n)], return_inverse=True)
    return groups


def build_index(old_index: pd.DataFrame, verbose: bool = True, src: Source | None = None,
                reference: tuple[pd.DataFrame, np.ndarray | None] | None = None,
                emb: np.ndarray | None = None) -> pd.DataFrame:
    """Quét một nguồn, loại ảnh trùng với ảnh đã có và chia tập theo nhóm.

    ``reference``: ``(chỉ mục các ảnh đã có, đặc trưng DINOv2 tương ứng hoặc None)``; mặc định là ``old_index``
    và chỉ dùng dHash (cách đã dùng cho DurianLDD). ``emb``: đặc trưng DINOv2 của chính nguồn này, theo thứ tự
    ``_scan``; có thì gom nhóm và so trùng bằng cả cosine.
    """
    src = SOURCES[SOURCE] if src is None else src
    index = _scan(src, verbose)
    ref_index, ref_emb = reference if reference is not None else (old_index, None)
    hashes = np.array([int(h, 16) for h in index["dhash"]], dtype=np.uint64)
    ref_hashes = np.array([int(h, 16) for h in ref_index["dhash"]], dtype=np.uint64)
    unit = _unit(emb) if emb is not None else None
    if unit is not None and ref_emb is not None:
        ref_unit = _unit(ref_emb)
        near_bits, near_cos, overlap = [], [], []
        for start in range(0, len(index), 256):
            cos = unit[start : start + 256] @ ref_unit.T
            bits = _popcount(hashes[start : start + 256, None] ^ ref_hashes[None, :])
            near_bits.append(bits.min(axis=1))
            near_cos.append(cos.max(axis=1))
            overlap.append(((cos >= EMB_DUP_COS) | ((bits <= data.NEAR_DUP_BITS) & (cos >= EMB_HASH_COS))).any(axis=1))
        index["near_old_bits"], index["near_old_cos"] = np.concatenate(near_bits), np.concatenate(near_cos)
        overlap = np.concatenate(overlap)
    else:
        index["near_old_bits"] = nearest_distance(hashes, ref_hashes)
        overlap = (index["near_old_bits"] <= data.NEAR_DUP_BITS).to_numpy()
    index["group"] = _groups(index["md5"].to_numpy(), hashes, unit)

    index["status"] = "keep"
    overlap = overlap | index["md5"].isin(set(ref_index["md5"])).to_numpy()
    index.loc[overlap, "status"] = "drop_overlap_v2"
    for _, group in index.groupby("group"):
        if group["label"].nunique() > 1:
            index.loc[group.index, "status"] = "drop_label_conflict"
    kept = index["status"] == "keep"
    duplicated = index.loc[kept].duplicated(subset="md5", keep="first")
    index.loc[duplicated.index[duplicated], "status"] = "drop_exact_duplicate"
    if unit is not None:                       # bản lật / xoay của cùng một ảnh: chỉ giữ một bản mỗi nhóm cosine
        same_image = index.loc[index["status"] == "keep"].duplicated(subset="group", keep="first")
        index.loc[same_image.index[same_image], "status"] = "drop_exact_duplicate"

    # Cả nhóm theo tập "chặt" nhất mà một ảnh của nhóm thuộc về: test > val > train.
    rank = {"train": 0, "val": 1, "test": 2}
    group_split = index.groupby("group")["orig_split"].agg(lambda s: max(s, key=rank.get))
    index["split"] = index["group"].map(group_split)
    index.loc[index["status"] != "keep", "split"] = "dropped"
    return index


def load_index(old_index: pd.DataFrame | None = None, refresh: bool = False, source: str = SOURCE) -> pd.DataFrame:
    """Chỉ mục của một nguồn thêm. Dựng lại khi chưa có hoặc ``refresh=True``.

    DurianLDD dùng dHash như lúc đầu. Các nguồn sau dùng thêm đặc trưng DINOv2 (cần GPU khi dựng): so với mọi
    ảnh của bản 2 và của các nguồn đứng trước trong ``SOURCES``.
    """
    src = SOURCES[source]
    if src.index_path.exists() and not refresh:
        return pd.read_csv(src.index_path, encoding="utf-8", dtype={"dhash": str})
    old = data.load_index() if old_index is None else old_index
    if source == SOURCE:
        index = build_index(old, src=src)
    else:
        from . import embed

        scanned = _scan(src, verbose=True)
        cache = load_cache(scanned, refresh=True, source=source)
        emb = embed.extract(EMB_NAME, cache, batch_size=32)
        np.save(src.emb_path, emb)
        parts, embs = [old[["path", "md5", "dhash"]]], [np.load(data.DEEP_DIR / f"emb_{EMB_NAME}.npy")]
        for key, earlier in SOURCES.items():
            if key == source:
                break
            parts.append(load_index(old, source=key)[["path", "md5", "dhash"]])
            embs.append(np.load(earlier.emb_path))
        index = build_index(old, src=src, reference=(pd.concat(parts, ignore_index=True), np.concatenate(embs)),
                            emb=emb)
    index.to_csv(src.index_path, index=False, encoding="utf-8")
    return index


def load_cache(index: pd.DataFrame, refresh: bool = False, source: str = SOURCE) -> np.ndarray:
    """Bộ đệm ``uint8`` ``[N, 320, 320, 3]`` của mọi dòng trong chỉ mục một nguồn, ánh xạ từ đĩa."""
    path = SOURCES[source].cache_path
    shape = (len(index), data.CACHE_SIZE, data.CACHE_SIZE, 3)
    if path.exists() and not refresh:
        cache = np.load(path, mmap_mode="r")
        if cache.shape == shape:
            return cache
    cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=shape)
    for i, relative in enumerate(index["path"]):
        cache[i] = data.to_square(data.read_rgb(config.RAW_DIR / relative), data.CACHE_SIZE)
    cache.flush()
    return np.load(path, mmap_mode="r")


class StackedCache:
    """Ghép nhiều bộ đệm ánh xạ bộ nhớ thành một, đánh chỉ số liên tiếp, không chép dữ liệu ra RAM.

    Chỉ cần ``shape`` và phép lấy theo mảng chỉ số - đúng những gì ``finetune`` dùng.
    """

    def __init__(self, *parts: np.ndarray) -> None:
        self.parts = parts
        self.offsets = np.cumsum([0] + [len(part) for part in parts])
        self.shape = (int(self.offsets[-1]), *parts[0].shape[1:])
        self.dtype = parts[0].dtype

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows) -> np.ndarray:
        rows = np.asarray(rows)
        out = np.empty((len(rows), *self.shape[1:]), dtype=self.dtype)
        for k, part in enumerate(self.parts):
            mask = (rows >= self.offsets[k]) & (rows < self.offsets[k + 1])
            if mask.any():
                out[mask] = part[rows[mask] - self.offsets[k]]
        return out


def available_sources() -> list[str]:
    """Các nguồn thêm đã có chỉ mục, theo thứ tự trong ``SOURCES`` (thứ tự này giữ cố định chỉ số dòng ghép)."""
    return [key for key, src in SOURCES.items() if src.index_path.exists()]


def combined(refresh: bool = False, sources: list[str] | None = None) -> tuple[pd.DataFrame, StackedCache]:
    """Chỉ mục bản 2 nối với chỉ mục các nguồn thêm (cột chung), cùng bộ đệm ghép tương ứng.

    Dòng ``i`` của chỉ mục ghép là ảnh ``i`` của bộ đệm ghép. Nguồn thêm luôn nối theo thứ tự ``SOURCES`` nên
    thêm một nguồn mới không làm đổi chỉ số dòng của các nguồn trước. Cột ``split``: ``dev`` / ``test`` cho
    bản 2, ``train`` / ``val`` / ``test`` cho nguồn thêm, ``dropped`` cho ảnh bị loại.
    """
    old = data.load_index()
    columns = ["path", "source", "label", "split", "fold", "group", "status"]
    parts, caches, offset = [old[columns]], [data.load_cache(old)], int(old["group"].max()) + 1
    for key in sources if sources is not None else available_sources():
        new = load_index(old, refresh=refresh, source=key)
        parts.append(new.assign(fold=-1, group=new["group"] + offset)[columns])
        caches.append(load_cache(new, refresh=refresh, source=key))
        offset += int(new["group"].max()) + 1
    return pd.concat(parts, ignore_index=True), StackedCache(*caches)

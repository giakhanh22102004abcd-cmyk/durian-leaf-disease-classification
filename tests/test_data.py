"""Chỉ mục dữ liệu: nhãn thống nhất, nhóm ảnh gần trùng, chia tập không rò rỉ, giải nén an toàn."""

from __future__ import annotations

import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest

from durian_leaf import config
from durian_leaf.deep import data, prepare, taxonomy
from durian_leaf.env import risk

FIELD_FOLDERS = {
    "anthracnose_disease": "anthracnose", "canker_disease": "canker", "fruit_rot": "fruit_rot",
    "mealybug_infestation": "mealybug", "pink_disease": "pink_disease", "sooty_mold": "sooty_mold",
    "stem_blight": "stem_blight", "stem_cracking_ gummosis": "gummosis", "thrips_disease": "thrips",
    "yellow_leaf": "yellow_leaf",
}


def texture(seed: int, size: int = 96) -> np.ndarray:
    """Ảnh có cấu trúc mịn, khác nhau rõ giữa các seed (dHash ổn định trước nén JPEG)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    return cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)


def write(path, image, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])


def test_taxonomy_is_consistent():
    assert taxonomy.N_CLASSES == 16 == len(set(taxonomy.CLASS_KEYS))
    assert taxonomy.CLASS_KEYS[:15] == taxonomy.V2_CLASS_KEYS and taxonomy.CLASS_KEYS[15] == "psyllid"
    assert set(taxonomy.LEAF_FOLDER_TO_KEY.values()) == set(taxonomy.classes_of_source(taxonomy.SOURCE_LEAF))
    assert {taxonomy.field_folder_to_key(folder) for folder in FIELD_FOLDERS} == set(
        taxonomy.classes_of_source(taxonomy.SOURCE_FIELD)
    )
    for folder, key in FIELD_FOLDERS.items():
        assert taxonomy.field_folder_to_key(folder) == key
    assert taxonomy.field_folder_to_key("random_folder") is None
    # Thán thư là lớp duy nhất có ở cả hai nguồn.
    shared = [c.key for c in taxonomy.CLASSES if len(c.sources) == 2]
    assert shared == ["anthracnose"]
    # Mỗi lớp đều có hồ sơ thời tiết và mức ảnh hưởng hợp lệ.
    assert set(risk.PROFILES) == set(taxonomy.CLASS_KEYS)
    assert all(0 <= c.severity <= 3 for c in taxonomy.CLASSES)
    assert taxonomy.CLASS_INFO["healthy"].severity == 0


def test_dhash_survives_recompression_but_separates_different_images():
    image = texture(1, 256)
    recompressed = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)
    smaller = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)

    def distance(a, b):
        return bin(int(data.dhash64(a)) ^ int(data.dhash64(b))).count("1")

    assert distance(image, recompressed) <= data.NEAR_DUP_BITS
    assert distance(image, smaller) <= data.NEAR_DUP_BITS
    assert distance(image, texture(2, 256)) > data.NEAR_DUP_BITS


@pytest.fixture()
def tiny_dataset(tmp_path, monkeypatch):
    """Hai nguồn nhỏ có sẵn ảnh trùng, ảnh gần trùng và một cặp gần trùng mang hai nhãn."""
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    leaf, field = tmp_path / "leaf", tmp_path / "field"
    seed = 0
    for folder in taxonomy.LEAF_FOLDER_TO_KEY:
        for i in range(12):
            seed += 1
            write(leaf / "train" / folder / f"{i}.jpg", texture(seed))
    for folder in ("anthracnose_disease", "fruit_rot", "yellow_leaf"):
        for i in range(12):
            seed += 1
            write(field / "Train" / folder / f"{i}.jpg", texture(seed))
    base = texture(1000)
    write(leaf / "train" / "Leaf_Algal" / "near_a.jpg", base, quality=95)
    write(leaf / "test" / "Leaf_Algal" / "near_b.jpg", base, quality=55)          # gần trùng, khác thư mục gốc
    duplicate = (leaf / "train" / "Leaf_Healthy" / "0.jpg").read_bytes()
    (leaf / "val" / "Leaf_Healthy").mkdir(parents=True)
    (leaf / "val" / "Leaf_Healthy" / "copy.jpg").write_bytes(duplicate)            # trùng hoàn toàn
    conflict = texture(2000)
    write(field / "Train" / "fruit_rot" / "conflict.jpg", conflict, quality=95)
    write(field / "Test" / "yellow_leaf" / "conflict.jpg", conflict, quality=60)   # gần trùng nhưng hai nhãn
    return leaf, field


def test_index_groups_duplicates_and_splits_without_leakage(tiny_dataset):
    leaf, field = tiny_dataset
    index = data.assign_splits(data.build_index(leaf, field, verbose=False))

    assert (index["status"] == "drop_exact_duplicate").sum() == 1
    conflict = index[index["path"].str.endswith("conflict.jpg")]
    assert set(conflict["status"]) == {"drop_label_conflict"} and set(conflict["split"]) == {"dropped"}
    near = index[index["path"].str.contains("near_")]
    assert near["group"].nunique() == 1 and near["split"].nunique() == 1 and near["fold"].nunique() == 1

    kept = data.usable(index)
    assert set(kept["split"]) == {"dev", "test"}
    assert kept.groupby("group")["split"].nunique().max() == 1            # một nhóm không bao giờ nằm ở hai phía
    assert kept[kept["split"] == "dev"].groupby("group")["fold"].nunique().max() == 1
    assert set(kept.loc[kept["split"] == "dev", "fold"]) == set(range(data.N_FOLDS))
    assert (kept.loc[kept["split"] == "test", "fold"] == -1).all()
    # Nhóm của hai nguồn không trùng mã, và mỗi nguồn đều có ảnh kiểm thử.
    groups = kept.groupby("source")["group"].agg(set)
    assert not (groups[taxonomy.SOURCE_LEAF] & groups[taxonomy.SOURCE_FIELD])
    assert (kept[kept["split"] == "test"].groupby("source").size() > 0).all()
    assert set(index.loc[index["source"] == taxonomy.SOURCE_FIELD, "orig_split"]) == {"train", "test"}


def test_splits_are_deterministic_and_per_source(tiny_dataset):
    leaf, field = tiny_dataset
    both = data.assign_splits(data.build_index(leaf, field, verbose=False))
    again = data.assign_splits(data.build_index(leaf, field, verbose=False))
    pd.testing.assert_frame_equal(both, again)
    leaf_only = data.assign_splits(data.build_index(leaf, field / "missing", verbose=False))
    merged = both[both["source"] == taxonomy.SOURCE_LEAF].reset_index(drop=True)
    # Thêm nguồn thứ hai không làm đổi phép chia của nguồn thứ nhất.
    assert list(merged["split"]) == list(leaf_only["split"]) and list(merged["fold"]) == list(leaf_only["fold"])


def _png(image) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


def test_field_extraction_is_safe_and_shrinks_images(tmp_path):
    big = texture(5, 1600)
    inner_path = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner_path, "w") as inner:
        inner.writestr("Set/Train/fruit_rot/1.png", _png(big))
        inner.writestr("Set/Train/fruit_rot/2.jpg", cv2.imencode(".jpg", texture(6, 224))[1].tobytes())
        inner.writestr("Set/Train/fruit_rot/2.png", _png(texture(7, 300)))            # trùng tên, khác đuôi
        inner.writestr("__MACOSX/Set/Train/fruit_rot/._1.png", b"junk")
        inner.writestr("Set/Train/fruit_rot/.DS_Store", b"junk")
        inner.writestr("../../escape/Train/fruit_rot/evil.png", _png(texture(8, 64)))
        inner.writestr("Set/Train/fruit_rot/notes.txt", b"not an image")
        inner.writestr("Set/Train/fruit_rot/broken.png", b"not a png")
    outer_path = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer_path, "w") as outer:
        outer.write(inner_path, "Wrapper Folder/inner.zip")

    out = tmp_path / "out"
    count = prepare.extract_field(outer_path, out, max_side=512, log=lambda *_: None)

    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.jpg"))
    assert files == ["Train/fruit_rot/1.jpg", "Train/fruit_rot/2.jpg", "Train/fruit_rot/evil.jpg"]
    assert not (tmp_path / "escape").exists() and not list(tmp_path.parent.glob("escape"))
    manifest = pd.read_csv(out / "manifest.csv")
    assert count == len(manifest) == 3
    first = manifest.set_index("path").loc["Train/fruit_rot/1.jpg"]
    assert (first["width_original"], first["height_original"]) == (1600, 1600)
    assert max(cv2.imread(str(out / "Train/fruit_rot/1.jpg")).shape[:2]) == 512
    # Cặp trùng tên: bản đứng sau trong tệp nén (PNG 300 px) được giữ.
    second = manifest.set_index("path").loc["Train/fruit_rot/2.jpg"]
    assert second["suffix_original"] == ".png" and second["width_original"] == 300


def test_leaf_extraction_keeps_split_and_class_folders(tmp_path):
    archive = tmp_path / "leaf.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("Release/train/Leaf_Algal/a.jpg", cv2.imencode(".jpg", texture(1))[1].tobytes())
        handle.writestr("Release/test/Leaf_Healthy/b.jpg", cv2.imencode(".jpg", texture(2))[1].tobytes())
        handle.writestr("Release/readme.txt", b"hello")
    out = tmp_path / "leaf"
    assert prepare.extract_leaf(archive, out, log=lambda *_: None) == 2
    assert (out / "train" / "Leaf_Algal" / "a.jpg").exists() and (out / "test" / "Leaf_Healthy" / "b.jpg").exists()

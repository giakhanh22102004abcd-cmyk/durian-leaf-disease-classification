"""Bước 1 - tải hai bộ dữ liệu, giải nén an toàn, dựng chỉ mục thống nhất và bộ đệm ảnh 320 px.

Sau bước này có:

- ``data/raw/Durian_Leaf_Diseases_v5/`` và ``data/raw/Durian_Ten_Diseases_VinhLong/`` (ảnh);
- ``data/processed/deep/unified_index.csv``: mỗi ảnh một dòng - nguồn, nhãn thống nhất, MD5, dHash, nhóm gần
  trùng, ``split`` (dev / test) và ``fold``;
- ``data/processed/deep/images_320.npy``: mọi ảnh đã ép về 320 x 320, đọc bằng ánh xạ bộ nhớ.

Tệp zip tải về bị xóa sau khi giải nén xong (thêm ``--keep-zip`` để giữ lại).
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from durian_leaf.deep import data, prepare, taxonomy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep-zip", action="store_true", help="giữ tệp zip sau khi giải nén")
    parser.add_argument("--refresh", action="store_true", help="dựng lại chỉ mục và bộ đệm dù đã có")
    args = parser.parse_args()

    for dataset, folder, extract in (
        (prepare.LEAF, data.LEAF_DIR, prepare.extract_leaf),
        (prepare.FIELD, data.FIELD_DIR, prepare.extract_field),
    ):
        if folder.is_dir() and any(folder.iterdir()):
            print(f"Đã có {folder.name}, bỏ qua tải và giải nén.")
            continue
        archive = prepare.download(dataset)
        extract(archive, folder)
        if not args.keep_zip:
            archive.unlink()

    index = data.load_index(refresh=args.refresh)
    data.load_cache(index, refresh=args.refresh)
    kept = data.usable(index)
    print(f"\nChỉ mục: {len(index)} ảnh, dùng {len(kept)}, loại {len(index) - len(kept)}")
    print(index["status"].value_counts().to_string())
    table = (
        kept.groupby(["source", "label", "split"]).size().unstack("split", fill_value=0)
        .assign(tổng=lambda frame: frame.sum(axis=1))
    )
    table.index = [f"{source:12s} {taxonomy.CLASS_INFO[label].name_vi}" for source, label in table.index]
    print(table.to_string())
    sizes = kept.groupby("group").size()
    print(f"Nhóm gần trùng: {len(sizes)} nhóm, {(sizes > 1).sum()} nhóm có từ 2 ảnh, nhóm lớn nhất {sizes.max()} ảnh")


if __name__ == "__main__":
    main()

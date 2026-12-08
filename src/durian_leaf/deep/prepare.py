"""Tải và giải nén hai bộ dữ liệu từ Mendeley Data.

Hai tệp tải về đều là "zip lồng zip". Việc giải nén ở đây không dùng ``extractall``: từng mục được đọc ra,
chỉ nhận tệp ảnh, bỏ tệp rác của macOS (``__MACOSX``, ``._*``, ``.DS_Store``) và đường dẫn đích luôn được dựng
lại từ các phần tên đã lọc, nên một tệp nén xấu không thể ghi ra ngoài thư mục dữ liệu.

Bộ Vĩnh Long nặng 5,4 GB vì ảnh gốc chụp bằng điện thoại ở 12 MP. Mô hình chỉ nhìn ảnh 320 px, nên khi giải
nén mỗi ảnh được thu về cạnh dài ``FIELD_MAX_SIDE`` và lưu JPEG; MD5, kích thước và dung lượng của **tệp gốc**
được ghi vào ``manifest.csv`` để bước phát hiện ảnh trùng vẫn làm trên dữ liệu gốc. Thư mục kết quả nặng
khoảng một phần mười bản gốc.
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from .. import config

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
FIELD_MAX_SIDE = 1024
FIELD_JPEG_QUALITY = 92
CHUNK = 8 * 1024 * 1024
DOWNLOAD_DIR = config.RAW_DIR / "_downloads"


@dataclass(frozen=True)
class Dataset:
    key: str
    title: str
    doi: str
    page: str
    url: str
    zip_name: str
    size: int
    sha256: str
    license: str = "CC BY 4.0"


LEAF = Dataset(
    key="mendeley_v5",
    title="A Durian Leaf Image Dataset of Common Diseases in Vietnam for Agricultural Diagnosis (bản 5)",
    doi="10.17632/pxzvksbwnj.5",
    page="https://data.mendeley.com/datasets/pxzvksbwnj/5",
    url="https://data.mendeley.com/public-api/zip/pxzvksbwnj/download/5",
    zip_name="pxzvksbwnj-5.zip",
    size=181_828_492,
    sha256="88373be6512e0d9c8250b474d523a8d4bd1d8208f87b1dde02656e60e8613e5f",
)
FIELD = Dataset(
    key="vinhlong",
    title="Image Dataset of Ten Durian Diseases Captured in Real-Field Conditions in Vinh Long, Vietnam",
    doi="10.17632/mhjwyb5p48.1",
    page="https://data.mendeley.com/datasets/mhjwyb5p48/1",
    url="https://data.mendeley.com/public-api/zip/mhjwyb5p48/download/1",
    zip_name="mhjwyb5p48-1.zip",
    size=5_392_645_775,
    sha256="54f7ed8e0d5bf18556504a54b55bc5b7ee595e479515cd0ff1791215b384d80c",
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def download(dataset: Dataset, directory: Path = DOWNLOAD_DIR, log=print) -> Path:
    """Tải tệp zip (tải tiếp nếu đang dở) rồi kiểm dung lượng và SHA-256. Trả về đường dẫn tệp."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / dataset.zip_name
    have = target.stat().st_size if target.exists() else 0
    if have < dataset.size:
        log(f"Tải {dataset.zip_name}: đã có {have / 1e6:.0f} / {dataset.size / 1e6:.0f} MB")
        request = urllib.request.Request(dataset.url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(request, timeout=120) as response, target.open("ab" if have else "wb") as out:
            if have and response.status != 206:            # máy chủ không hỗ trợ tải tiếp: ghi lại từ đầu
                out.seek(0)
                out.truncate()
            shutil.copyfileobj(response, out, length=CHUNK)
    size = target.stat().st_size
    if size != dataset.size:
        raise OSError(f"{target.name}: dung lượng {size} byte, mong đợi {dataset.size}. Chạy lại để tải tiếp.")
    if dataset.sha256 and sha256_of(target) != dataset.sha256:
        raise OSError(f"{target.name}: SHA-256 không khớp, tệp có thể đã hỏng. Xóa tệp và tải lại.")
    return target


def _clean_parts(name: str) -> tuple[str, ...] | None:
    """Các phần của đường dẫn trong zip sau khi lọc; ``None`` nếu là tệp rác hoặc không phải ảnh."""
    parts = tuple(part for part in PurePosixPath(name.replace("\\", "/")).parts if part not in ("", ".", "..", "/"))
    if not parts or "__MACOSX" in parts or parts[-1].startswith("."):
        return None
    if any(":" in part for part in parts) or Path(parts[-1]).suffix.lower() not in IMAGE_SUFFIXES:
        return None
    return parts


def _open_inner(zip_path: Path, work_dir: Path) -> zipfile.ZipFile:
    """Mở zip chứa ảnh. Nếu tệp tải về chỉ bọc một zip khác thì chép zip bên trong ra ``work_dir`` trước."""
    outer = zipfile.ZipFile(zip_path)
    files = [info for info in outer.infolist() if not info.is_dir()]
    inner = [info for info in files if info.filename.lower().endswith(".zip")]
    if len(files) == 1 and len(inner) == 1:
        target = work_dir / "inner.zip"
        with outer.open(inner[0]) as source, target.open("wb") as out:
            shutil.copyfileobj(source, out, length=CHUNK)       # zipfile kiểm CRC khi đọc hết luồng
        outer.close()
        return zipfile.ZipFile(target)
    return outer


def _target(root: Path, parts: tuple[str, ...]) -> Path:
    target = root.joinpath(*parts)
    if root.resolve() not in target.resolve().parents:
        raise OSError(f"Đường dẫn trong zip thoát ra ngoài thư mục dữ liệu: {'/'.join(parts)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def extract_leaf(zip_path: Path, out_dir: Path, log=print) -> int:
    """Giải nén bộ ảnh lá, giữ cấu trúc ``<train|val|test>/<Leaf_X>/<tên>``. Trả về số ảnh."""
    count = 0
    with tempfile.TemporaryDirectory(dir=zip_path.parent) as work:
        with _open_inner(zip_path, Path(work)) as archive:
            for info in archive.infolist():
                parts = None if info.is_dir() else _clean_parts(info.filename)
                if parts is None or len(parts) < 3:
                    continue
                with archive.open(info) as source, _target(out_dir, parts[-3:]).open("wb") as out:
                    shutil.copyfileobj(source, out)
                count += 1
    log(f"Bộ ảnh lá: {count} ảnh -> {out_dir}")
    return count


def extract_field(zip_path: Path, out_dir: Path, max_side: int = FIELD_MAX_SIDE, log=print) -> int:
    """Giải nén bộ Vĩnh Long thành ``<Train|Validation|Test>/<lớp>/<tên>.jpg`` đã thu nhỏ, kèm ``manifest.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(dir=zip_path.parent) as work:
        with _open_inner(zip_path, Path(work)) as archive:
            members = [(info, _clean_parts(info.filename)) for info in archive.infolist() if not info.is_dir()]
            members = [(info, parts) for info, parts in members if parts is not None and len(parts) >= 3]
            for i, (info, parts) in enumerate(members):
                data = archive.read(info)
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    log(f"   bỏ qua (không giải mã được): {info.filename}")
                    continue
                height, width = image.shape[:2]
                scale = max_side / max(height, width)
                if scale < 1.0:
                    image = cv2.resize(
                        image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
                    )
                relative = PurePosixPath(*parts[-3:]).with_suffix(".jpg")
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, FIELD_JPEG_QUALITY])
                if not ok:
                    raise OSError(f"Không mã hóa được {relative}")
                _target(out_dir, relative.parts).write_bytes(encoded.tobytes())
                # 14 cặp tệp trong bộ gốc chỉ khác đuôi (một bản JPG 224 px, một bản PNG lớn hơn của cùng số
                # ảnh). Hai bản ra cùng một tên .jpg nên chỉ bản đứng sau trong tệp nén được giữ.
                rows[relative.as_posix()] = {
                    "path": relative.as_posix(), "md5_original": hashlib.md5(data).hexdigest(),
                    "width_original": width, "height_original": height, "bytes_original": len(data),
                    "suffix_original": Path(parts[-1]).suffix.lower(),
                }
                if (i + 1) % 500 == 0:
                    log(f"   đã giải nén {i + 1}/{len(members)} ảnh")
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    log(f"Bộ Vĩnh Long: {len(rows)} ảnh (cạnh dài tối đa {max_side} px) -> {out_dir}")
    return len(rows)

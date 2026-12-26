"""Bước 9 - ra khỏi phòng thí nghiệm: ảnh không có cây, ảnh trên nền trắng, vườn chưa từng thấy.

Các lệnh, chạy theo thứ tự (không cần GPU, cần ``git``):

``fetch``
    Lấy ảnh về ``data/raw/outside``: các kho GitHub ở đúng phiên bản đã ghi trong ``SOURCES``, ảnh COCO val2017, và bộ
    VNDurLeaf của bước 8.
``features``
    Chạy mô hình đang dùng trên từng ảnh đúng như ứng dụng (ảnh gốc và ảnh lật), lưu logit, đặc trưng tầng giữa, độ nét
    và độ sáng.
``quality``
    Nới giới hạn "quá chói, quá tối, quá mờ" cho vừa cả bộ VNDurLeaf mà bản 3 học thêm, ghi mục ``quality_limits`` của
    thẻ mô hình và ``reports/outside.json``.
``scope``
    Học đầu nhận ra ảnh không có cây, đo trên các bộ không dùng để học, ghi ``models/durian_v3.scope.onnx``, mục
    ``scope`` của thẻ mô hình và ``reports/outside.json``.
``orchards``
    Chấm mô hình trên hai bộ ảnh có nhãn từ vườn chưa từng thấy, ghi thêm vào ``reports/outside.json``.
``figure``
    Vẽ điểm "trong ảnh có cây" của ảnh đời thường và ảnh sầu riêng (cần matplotlib).

Ảnh của các nguồn này không nằm trong kho mã, chỉ dùng để học một đầu 1.153 số và để đo.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass

import _bootstrap  # noqa: F401
import onnxruntime  # noqa: F401 - trên Windows phải nạp TRƯỚC scikit-learn, mà durian_leaf.deep nạp scikit-learn
import cv2
import numpy as np

from durian_leaf import config
from durian_leaf.deep import external, prepare, scope, taxonomy
from durian_leaf.serve import quality
from durian_leaf.serve.predictor import ImageError, decode_image, softmax, to_square

RAW = config.RAW_DIR / "outside"
CACHE = config.PROCESSED_DIR / "outside"
MODEL = config.MODELS_DIR / "durian_v3.onnx"
CARD = config.MODELS_DIR / "durian_v3.json"
PATCH = config.MODELS_DIR / "durian_v3.scope.onnx"
REPORT = config.REPORTS_DIR / "outside.json"
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
COCO_URL = "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco2017val.zip"
STRENGTH = 0.01             # độ mạnh của hồi quy logistic (C); 0,001 và 0,1 cho kết quả gần như nhau
THRESHOLD = -1.0            # điểm từ mức này: coi là có cây. Đặt dưới 0 vì đuổi nhầm ảnh sầu riêng của nhà vườn tệ hơn
                            # để lọt một ảnh lạ


@dataclass(frozen=True)
class Source:
    key: str
    use: str                # plant: học, có cây - other: học, không có cây - test: chỉ để đo
    what: str
    repo: str = ""
    commit: str = ""
    folders: tuple[str, ...] = ()
    licence: str = ""
    limit: int = 0          # số ảnh rút ngẫu nhiên với hạt giống 0 (0: lấy hết)
    weight: float = 1.0     # trọng số mỗi ảnh khi học


SOURCES = (
    Source("imagenet", "other", "1.000 ảnh, mỗi lớp ImageNet một ảnh", "EliSchwartz/imagenet-sample-images",
           "bc69043e2862758a1906c6a24a792bb28c6bb2ff", (".",), "ImageNet, dùng cho nghiên cứu"),
    Source("durianldd", "plant", "lá sầu riêng trên cây, bộ DurianLDD", "Ahmadaduwa/durianLeafDisease",
           "44e2c4f82af42e0bff31fbfb52978af25619f678", ("data/dataSets",), "CC BY 4.0", limit=1000, weight=0.5),
    Source("roboflow", "plant", "lá sầu riêng, bộ Durian Diseases của Roboflow", "wenjuanLiu518/Durian_Leaf_Disease",
           "50efddd26fb8842b7a0b22e43d2dc62f7564449c", ("datasets/classify_dataset",), "CC BY 4.0"),
    Source("plantdoc", "plant", "lá của 13 loại cây khác ngoài ruộng (PlantDoc)", "pratikkayal/PlantDoc-Dataset",
           "5467f6012d78d1c446145d5f582da6096f852ae8", ("test",), "CC BY 4.0"),
    Source("agml", "plant", "ảnh minh họa các bộ dữ liệu nông nghiệp trên trang AgML: lá, cành, vỏ cây, sâu hại",
           "Project-AgML/project-agml.github.io", "a2920d2c6770d4ae2f8f8e9dfd54f5af6a38db80",
           ("static/img/agml/sample_images",)),
    Source("fruit", "plant", "trái sầu riêng", "faizrahmadani/model-cnn-gambar-durian",
           "639ecf5cdd2f0b6ce59d3fcab7f05ac35bf64e5e", ("datasets_full",)),
    Source("samples", "plant", "17 ảnh mẫu của ứng dụng", licence="CC BY 4.0", weight=5.0),
    Source("coco", "test", "ảnh đời thường, COCO val2017", licence="ảnh Flickr, COCO", limit=1000),
    Source("uit", "test", "lá sầu riêng ở Chợ Lách, Bến Tre, chụp tháng 5 và 6/2022",
           "ptatien0307/detect_disease_on_durian_leaf", "bff69e9fb9d6c18ea77a4bf21db16e4457aa01f4",
           ("FinalProject/Data/Train", "FinalProject/Data/Valid", "FinalProject/Data/Test")),
    Source("phone", "test", "lá sầu riêng cầm trên tay, chụp bằng điện thoại, tháng 11/2026",
           "vietquang200456-art/Data_Durian_leaf", "0016ff88ce37bfbcac8bb1ede54a4221a1667fa9", ("data",), limit=1000),
    Source("mixed", "test", "lá sầu riêng, tập thử của Durian_Leaf_Disease", "wenjuanLiu518/Durian_Leaf_Disease",
           "50efddd26fb8842b7a0b22e43d2dc62f7564449c", ("datasets_test",)),
    Source("vndurleaf", "test", "lá sầu riêng hái rời trên giấy hoặc nền trơn, bộ VNDurLeaf", licence="Apache 2.0"),
    Source("parts", "test", "lá, trái, cành, thân sầu riêng và rệp, ảnh minh họa của ứng dụng Smart Chomka",
           "yeabkhemra/smart-chomka", "bd98042f93e585b2f70118accc38d21ac4e98f37",
           tuple(f"smart-chomka-pwa-preview-v65/assets/disease_{folder}" for folder in ("examples", "guides_real", "user"))),
)
BY_KEY = {source.key: source for source in SOURCES}

# Lớp ImageNet có cây, quả, nấm hoặc sâu bọ: không dùng làm ví dụ "không có cây".
LIVING = set("""daisy yellow_lady's_slipper corn acorn hip buckeye coral_fungus agaric gyromitra stinkhorn earthstar
hen-of-the-woods bolete ear rapeseed head_cabbage broccoli cauliflower zucchini spaghetti_squash acorn_squash
butternut_squash cucumber artichoke bell_pepper cardoon mushroom Granny_Smith strawberry orange lemon fig pineapple
banana jackfruit custard_apple pomegranate hay pot greenhouse tiger_beetle ladybug ground_beetle long-horned_beetle
leaf_beetle dung_beetle rhinoceros_beetle weevil fly bee ant grasshopper cricket walking_stick cockroach mantis
cicada leafhopper lacewing dragonfly damselfly admiral ringlet monarch cabbage_butterfly sulphur_butterfly lycaenid
snail slug""".split())
# Tờ ảnh ghép của AgML: tên có một trong các chữ này thì là lá, cành, vỏ cây hoặc sâu hại chụp gần.
SHEETS = ("leaf", "disease", "blight", "rust", "pest", "insect", "SapBark")
SHEETS_SKIP = ("uav", "seed", "kernel", "grain", "multispec", "stomata", "sentinel", "microscop",
               "durian_disease_classification_vietnam")
TILES_PER_SHEET = 12
DURIANS = ("uit", "phone", "mixed", "vndurleaf", "parts")    # ảnh sầu riêng không dùng để học bước nhận ra ảnh lạ


def fetch(source: Source) -> None:
    target = RAW / source.key
    if source.key == "vndurleaf":
        src = external.SOURCES[source.key]
        if not any(src.raw_dir.rglob("*.jp*g")):
            (prepare.extract_field if src.resized else prepare.extract_leaf)(prepare.download(src.dataset), src.raw_dir)
    elif source.key == "coco":
        target.mkdir(parents=True, exist_ok=True)
        archive = target / "coco2017val.zip"
        if not archive.exists():
            urllib.request.urlretrieve(COCO_URL, archive)
        if not any(target.glob("*.jpg")):
            with zipfile.ZipFile(archive) as bundle:
                for info in bundle.infolist():
                    name = info.filename.rsplit("/", 1)[-1]
                    if name.endswith(".jpg"):
                        (target / name).write_bytes(bundle.read(info))
    elif source.repo and not target.exists():
        def git(*args: str) -> None:
            subprocess.run(["git", "-C", str(target), *args], check=True)

        target.mkdir(parents=True)
        patterns = ["/*" if folder == "." else f"/{folder}/" for folder in source.folders]
        git("init", "-q")
        git("remote", "add", "origin", f"https://github.com/{source.repo}.git")
        git("sparse-checkout", "set", "--no-cone", *patterns)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", source.commit)
        git("checkout", "-q", "FETCH_HEAD")


def photos(source: Source):
    """Sinh ``(tên, ảnh RGB)`` của một nguồn, luôn cùng thứ tự và cùng phép rút ngẫu nhiên."""
    pick = random.Random(0)
    if source.key == "agml":
        for path in sorted((RAW / "agml" / source.folders[0]).glob("*")):
            name = path.name
            if not any(word in name for word in SHEETS) or any(word in name.lower() for word in SHEETS_SKIP):
                continue
            sheet = scope.read_bgr(path)
            pieces = [] if sheet is None else [p for p in scope.split_sheet(sheet) if max(p.shape[:2]) <= 1100]
            order = list(range(len(pieces)))
            pick.shuffle(order)
            for i in sorted(order[: 64 if "SapBark" in name else TILES_PER_SHEET]):
                yield f"{path.stem}#{i}", cv2.cvtColor(pieces[i], cv2.COLOR_BGR2RGB)
        return
    if source.key == "vndurleaf":
        roots = [external.SOURCES[source.key].raw_dir]
    elif source.key == "samples":
        roots = [config.PROJECT_ROOT / "web" / "samples"]
    else:
        roots = [RAW / source.key / folder for folder in source.folders or (".",)]
    paths = sorted(p for root in roots for p in root.rglob("*") if p.suffix.lower() in SUFFIXES)
    if source.limit:
        pick.shuffle(paths)
        paths = paths[: source.limit]
    base = roots[0].parent if len(roots) > 1 else roots[0]
    for path in paths:
        try:
            yield path.relative_to(base).as_posix(), decode_image(path.read_bytes())
        except ImageError:
            print(f"   bỏ qua, không đọc được: {path.name}")


def extract(source: Source, session, card: dict) -> None:
    names, logits, features, measured = [], [], [], []
    for name, image in photos(source):
        square = to_square(image, card["input_size"])
        x = np.ascontiguousarray(square.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = session.run(["logits", "scope_features"], {"image": np.concatenate([x, x[:, :, :, ::-1]])})
        names.append(name)
        logits.append(out[0].mean(axis=0))
        features.append(out[1].mean(axis=0))
        seen = quality.measure(square)
        measured.append((min(image.shape[:2]), seen["sharpness"], seen["brightness"]))
        if len(names) % 200 == 0:
            print(f"   {source.key}: {len(names)} ảnh", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{source.key}.npz", names=np.array(names), logits=np.array(logits),
                        features=np.array(features, dtype=np.float32), measured=np.array(measured))
    print(f"{source.key}: {len(names)} ảnh")


def old_limits() -> dict:
    """Giới hạn ảnh của bản 2, bản 3 dùng lại nguyên."""
    return json.loads((config.MODELS_DIR / "durian_v2.json").read_text(encoding="utf-8"))["quality_limits"]


class Photos:
    """Kết quả đã lưu của một nguồn: lớp mô hình gọi, có đủ chắc không, ảnh có qua bước kiểm tra ảnh không."""

    def __init__(self, key: str, card: dict) -> None:
        data = np.load(CACHE / f"{key}.npz")
        self.names, self.features = data["names"], data["features"]
        self.side, self.sharpness, self.brightness = data["measured"].T
        probabilities = softmax(data["logits"] / card["temperature"])
        self.key, self.top = np.array(card["classes"])[probabilities.argmax(axis=1)], probabilities.max(axis=1)
        self.sure = self.top >= card["accept_threshold"]

    def clear(self, limits: dict) -> np.ndarray:
        """Ảnh qua được bước kiểm tra ảnh, cùng phép so với ``quality.assess``."""
        return ((self.side >= limits["min_side"]) & (self.sharpness >= limits["sharpness_min"])
                & (self.brightness >= limits["brightness_min"]) & (self.brightness <= limits["brightness_max"]))

    def __len__(self) -> int:
        return len(self.names)


def share(mask: np.ndarray) -> float:
    return round(float(np.mean(mask)), 4)


def cmd_quality(card: dict) -> dict:
    """Giới hạn cũ là phân vị của hai bộ ảnh bản 2, không có ảnh nào chụp trên giấy trắng. Bản 3 học thêm lá hái đặt
    trên giấy và nhận đúng, nhưng ứng dụng vẫn bắt chụp lại vì "quá chói". Khoảng mới bao cả phân vị của bộ này."""
    photos_ = Photos("vndurleaf", card)
    split = np.array([name.split("/")[-3] for name in photos_.names])
    label = np.array([taxonomy.LEAF_FOLDER_TO_KEY[name.split("/")[-2]] for name in photos_.names])
    learned, test, right = split != "test", split == "test", photos_.key == label
    old = old_limits()
    low, high = np.quantile(photos_.brightness[learned], [0.005, 0.995])
    new = {
        "min_side": old["min_side"],
        "sharpness_min": min(old["sharpness_min"], float(np.quantile(photos_.sharpness[learned], 0.01))),
        "brightness_min": min(old["brightness_min"], float(low)),
        "brightness_max": max(old["brightness_max"], float(high)),
    }

    def result(limits: dict) -> dict:
        named = photos_.sure & photos_.clear(limits)
        return {"named": share(named[test]), "right_when_named": share(right[test & named])}

    card["quality_limits"] = new
    return {"quality": {"n": int(test.sum()), "photos": BY_KEY["vndurleaf"].what, "before": {**old, **result(old)},
                        "after": {**new, **result(new)}}}


def cmd_scope(card: dict) -> dict:
    sets = {source.key: Photos(source.key, card) for source in SOURCES}
    other = sets["imagenet"]
    classes = np.array([name.split("_", 1)[1].rsplit(".", 1)[0] for name in other.names])
    thing = ~np.isin(classes, list(LIVING))
    plants = [source for source in SOURCES if source.use == "plant"]
    every = {key: np.ones(len(photos_), dtype=bool) for key, photos_ in sets.items()}

    def fit(negative: np.ndarray, hidden: dict[str, np.ndarray] | None = None) -> scope.Head:
        keep = {s.key: ~hidden[s.key] if hidden and s.key in hidden else every[s.key] for s in plants}
        return scope.fit_head(np.vstack([sets[s.key].features[keep[s.key]] for s in plants]), other.features[negative],
                              np.concatenate([np.full(keep[s.key].sum(), s.weight) for s in plants]), STRENGTH)

    # Ảnh ImageNet: học trên nửa số lớp, đo trên nửa kia, rồi đổi vai: loại đồ vật đem đo luôn là loại chưa thấy.
    half = np.arange(len(other)) % 2 == 0
    score = np.empty(len(other))
    for part in (half, ~half):
        score[~part] = fit(part & thing).score(other.features[~part])
    head = fit(thing)

    def named(key: str, scores: np.ndarray, rows: np.ndarray) -> dict:
        """Tỉ lệ ảnh bị gọi tên một bệnh: ở bản 3 (giới hạn ảnh cũ) và ở bản này (giới hạn mới, có thêm bước nhận ra)."""
        photos_ = sets[key]
        return {"n": int(rows.sum()), "named_before": share((photos_.sure & photos_.clear(old_limits()))[rows]),
                "named_after": share((photos_.sure & photos_.clear(card["quality_limits"]) & (scores >= THRESHOLD))[rows])}

    def durian(key: str, used: scope.Head, rows: np.ndarray) -> dict:
        away = used.score(sets[key].features[rows]) < THRESHOLD
        return {"n": int(rows.sum()), "turned_away": int(away.sum())}

    bark = np.array(["SapBark" in name for name in sets["agml"].names])
    durian_tops = np.concatenate([sets[key].top for key in DURIANS])
    tested = {
        "everyday_photos": named("coco", head.score(sets["coco"].features), every["coco"]),
        "imagenet_unseen_classes": named("imagenet", score, thing),
        "durian_photos": {key: durian(key, head, every[key]) for key in DURIANS},
        # Giấu cả một loại ảnh lúc học rồi thử đúng loại đó: đo sự phụ thuộc vào việc đã thấy từng bộ phận của cây.
        "kind_left_out": {name: durian(key, fit(thing, {key: rows}), rows)
                          for name, key, rows in (("samples", "samples", every["samples"]),
                                                  ("fruit", "fruit", every["fruit"]), ("bark", "agml", bark))},
        # Cách rẻ nhất là chỉ nâng ngưỡng xác suất: chặn được ảnh lạ thì cũng mất phần lớn ảnh sầu riêng.
        "threshold_alone": [{"threshold": value, "everyday_named": share(sets["coco"].top >= value),
                             "durian_named": share(durian_tops >= value)} for value in (card["accept_threshold"], 0.95, 0.99)],
        # Lá cây khác vẫn là cây, bước này cho qua: giới hạn phải nói rõ.
        "other_crops": named("plantdoc", head.score(sets["plantdoc"].features), every["plantdoc"]),
    }
    PATCH.write_bytes(scope.head_patch(head))
    card["scope"] = {
        "file": PATCH.name, "threshold": THRESHOLD,
        "text": "Điểm của một hồi quy logistic trên đặc trưng tầng 3 và 4 của chính mô hình; dưới ngưỡng nghĩa là "
                "ảnh không giống ảnh có cây, ứng dụng không gọi tên bệnh.",
        "tested": tested,
    }
    sources = {}
    for s in SOURCES:
        given = {"use": s.use, "what": s.what, "photos": int(thing.sum()) if s.key == "imagenet" else len(sets[s.key]),
                 "repo": s.repo, "commit": s.commit, "licence": s.licence}
        sources[s.key] = {name: value for name, value in given.items() if value}
    return {"scope": {"strength": STRENGTH, "threshold": THRESHOLD, "tested": tested}, "sources": sources}


def cmd_orchards(card: dict) -> dict:
    """Hai bộ có nhãn, mô hình chưa từng thấy. Nhãn của họ rộng hơn 16 lớp của dự án nên ghi lại cả lớp mô hình gọi.
    ``closest``: độ giống lớn nhất với ảnh DurianLDD, VNDurLeaf đã học (hai bản chép của cùng một ảnh: từ 0,99)."""
    learned = np.vstack([Photos(key, card).features for key in ("durianldd", "vndurleaf")])
    centre, spread = learned.mean(axis=0), learned.std(axis=0) + 1e-6

    def unit(features: np.ndarray) -> np.ndarray:
        z = (features - centre) / spread
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    learned, result = unit(learned), {}
    for key, labels in (
        ("uit", {"BinhThuong": "healthy", "ChayLa": "leaf_blight", "DomTrang": "algal_spot"}),
        ("roboflow", {"No Disease": "healthy", "Leaf Blight": "leaf_blight", "Algal Leaf Spot": "algal_spot",
                      "Leaf Spot": None}),
    ):
        photos_ = Photos(key, card)
        given = np.array([next(folder for folder in labels if f"/{folder}/" in f"/{name}") for name in photos_.names])
        sick, called_sick = given != next(iter(labels)), photos_.key != "healthy"
        by_label = {}
        for folder, own in labels.items():
            rows = given == folder
            by_label[folder] = {"n": int(rows.sum()), "called": dict(Counter(photos_.key[rows].tolist()).most_common())}
            if own:
                by_label[folder]["same_name"] = share(photos_.key[rows] == own)
        result[key] = {"n": len(photos_), "what": BY_KEY[key].what, "healthy_or_sick": share(sick == called_sick),
                       "by_label": by_label, "closest": round(float((unit(photos_.features) @ learned.T).max()), 2)}
    return {"orchards": result}


def draw_figure(card: dict) -> None:
    import importlib

    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fig07 = importlib.import_module("07_figures")
    head = scope.read_head(PATCH)
    durians = np.concatenate([head.score(Photos(key, card).features) for key in DURIANS])
    everyday = head.score(Photos("coco", card).features)
    fig07.style()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [name for name in ("Segoe UI", "Inter", "DejaVu Sans") if name in installed]
    fig, ax = fig07.canvas(7.6, 3.7, "Ảnh đời thường và ảnh sầu riêng tách hẳn nhau",
                           f"Điểm \"trong ảnh có cây\" của {fig07.number(len(everyday))} ảnh đời thường và "
                           f"{fig07.number(len(durians))} ảnh sầu riêng, đều không dùng để học", left=0.03, bottom=0.6)
    edges = np.arange(-12, 12.5, 0.5)
    for score, colour, name, x in ((everyday, "#9e9e9e", "Ảnh đời thường", -6.2), (durians, fig07.BLUE, "Ảnh sầu riêng", 5.2)):
        heights, _, _ = ax.hist(score.clip(-12, 12), bins=edges, weights=np.full(len(score), 1 / len(score)), color=colour,
                                edgecolor="white", linewidth=0.8)
        ax.text(x, heights.max() + 0.012, name, ha="center", fontsize=10, fontweight="semibold")
    ax.axvline(THRESHOLD, color=fig07.INK, linewidth=1.2)
    ax.text(THRESHOLD - 0.25, 0.205, "Dưới vạch này: ứng dụng nói\nkhông nhận ra cây trong ảnh", ha="right", va="top", fontsize=9.5)
    ax.set(yticks=[], xlim=(-12.3, 12.3), ylim=(0, 0.215), xlabel="Điểm (càng cao càng giống ảnh có cây)")
    ax.grid(False)
    fig07.save(fig, "ngoai_phong_thi_nghiem.png")


STUDIES = {"quality": cmd_quality, "scope": cmd_scope, "orchards": cmd_orchards}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("fetch", "features", *STUDIES, "figure"))
    parser.add_argument("--source", nargs="*", choices=list(BY_KEY), default=list(BY_KEY))
    args = parser.parse_args()
    card = json.loads(CARD.read_text(encoding="utf-8"))
    if args.command == "fetch":
        for key in args.source:
            print(f"== {key}: {BY_KEY[key].what}")
            fetch(BY_KEY[key])
    elif args.command == "features":
        session = scope.feature_session(MODEL)
        for key in args.source:
            extract(BY_KEY[key], session, card)
    elif args.command == "figure":
        draw_figure(card)
    else:
        report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
        report.update(STUDIES[args.command](card))
        for path, content in ((REPORT, report), (CARD, card)):
            path.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report[args.command], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

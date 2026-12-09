"""Bước 6 - chấm mô hình cuối trên tập kiểm thử (một lần) và ghi toàn bộ bằng chứng.

Thứ tự, để không quyết định nào dựa vào tập kiểm thử:

1. Gom kết quả kiểm định chéo của mọi mô hình đã thử (cổ điển, mạng đóng băng, tinh chỉnh).
2. Từ dự đoán ngoài fold của mạng được chọn: tìm hệ số nhiệt độ và ngưỡng chấp nhận tự động.
3. Áp hai con số đó, không sửa, lên tập kiểm thử: độ chính xác, macro-F1, khoảng tin cậy bootstrap, từng lớp,
   ma trận nhầm lẫn, theo từng nguồn ảnh, hiệu chỉnh, độ phủ - độ chính xác.
4. So với SVM trên đặc trưng thủ công trên đúng các ảnh lá kiểm thử (McNemar).
5. Phép thử điều kiện chụp, phép thử che vùng chú ý, phép thử chéo nguồn cho lớp thán thư.
6. Ghi ``reports/evidence.json`` (web và báo cáo cùng đọc), các bảng CSV và thẻ mô hình ``models/durian_v2.json``.

Bước 5 cần GPU; thêm ``--skip-gpu`` để bỏ qua (các mục tương ứng sẽ vắng trong tệp bằng chứng).
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import _bootstrap  # noqa: F401
import onnxruntime  # noqa: F401, I001 - trên Windows phải nạp TRƯỚC scikit-learn: nạp sau thì DLL của onnxruntime lỗi khởi tạo
import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from durian_leaf import config
from durian_leaf.deep import data, embed, metrics, prepare, taxonomy
from durian_leaf.serve import quality

PRETTY = {
    "dinov2_vits14": "DINOv2 ViT-S/14",
    "dinov2_vitb14": "DINOv2 ViT-B/14",
    "convnext_tiny": "ConvNeXt-Tiny",
    "convnextv2_tiny": "ConvNeXtV2-Tiny",
    "efficientnetv2_s": "EfficientNetV2-S",
    "mobilenetv4_m": "MobileNetV4-M",
}
SOURCE_NAMES = {taxonomy.SOURCE_LEAF: "Ảnh lá chụp cận (Mendeley bản 5)", taxonomy.SOURCE_FIELD: "Ảnh ngoài vườn (Vĩnh Long)"}
CLASS_IDS = {key: i for i, key in enumerate(taxonomy.V2_CLASS_KEYS)}
LEAF_KEYS = taxonomy.classes_of_source(taxonomy.SOURCE_LEAF)
LEAF_IDS = [CLASS_IDS[key] for key in LEAF_KEYS]
ATTENTION_FRACTION = 0.2


def name_of(key: str) -> str:
    return taxonomy.CLASS_INFO[key].name_vi


def load_oof(name: str) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]] | None:
    """Gộp logit ngoài fold của một mô hình tinh chỉnh. Trả về ``None`` nếu chưa đủ 5 fold."""
    paths = [data.DEEP_DIR / f"oof_ft_{name}_f{fold}.npz" for fold in range(data.N_FOLDS)]
    if not all(path.exists() for path in paths):
        return None
    parts = [np.load(path) for path in paths]
    rows = np.concatenate([part["rows"] for part in parts])
    logits = np.concatenate([part["logits"] for part in parts])
    return rows, logits, [part["rows"] for part in parts]


def collect_cv(labels: np.ndarray, is_leaf: np.ndarray) -> list[dict]:
    """Bảng so sánh mô hình bằng macro-F1 kiểm định chéo (trung bình ± độ lệch chuẩn qua 5 fold)."""
    rows: list[dict] = []
    classical = config.TABLES_DIR / "classical_leaf_cv.csv"
    if classical.exists():
        for record in pd.read_csv(classical).to_dict("records"):
            rows.append({"track": "leaf6", "model": f"{record['model']} trên 674 đặc trưng thủ công",
                         "family": "Học máy cổ điển", "f1_mean": record["cv_f1_macro_mean"],
                         "f1_std": record["cv_f1_macro_std"]})
    frozen = config.TABLES_DIR / "stage_a_frozen_cv.csv"
    if frozen.exists():
        for record in pd.read_csv(frozen).to_dict("records"):
            rows.append({"track": "all15" if record["track"].startswith("15") else "leaf6",
                         "model": f"{PRETTY.get(record['backbone'], record['backbone'])} đóng băng + hồi quy logistic",
                         "family": "Học máy trên đặc trưng học sâu", "f1_mean": record["cv_f1_macro_mean"],
                         "f1_std": record["cv_f1_macro_std"]})
    for path in sorted(data.DEEP_DIR.glob("oof_ft_*_f0.npz")):
        name = path.name[len("oof_ft_"):-len("_f0.npz")]
        loaded = load_oof(name)
        if loaded is None or name.endswith("-leaf"):
            continue
        _, _, fold_rows = loaded
        all_scores, leaf_scores = [], []
        for fold, rows_fold in enumerate(fold_rows):
            logits = np.load(data.DEEP_DIR / f"oof_ft_{name}_f{fold}.npz")["logits"]
            prediction = logits.argmax(1)
            all_scores.append(f1_score(labels[rows_fold], prediction, average="macro"))
            leaf = is_leaf[rows_fold]
            leaf_scores.append(
                f1_score(labels[rows_fold][leaf], prediction[leaf], labels=LEAF_IDS, average="macro", zero_division=0)
            )
        pretty = PRETTY.get(name, name)
        rows.append({"track": "all15", "model": f"{pretty} tinh chỉnh toàn mạng", "family": "Học sâu",
                     "f1_mean": float(np.mean(all_scores)), "f1_std": float(np.std(all_scores)), "key": name})
        rows.append({"track": "leaf6", "model": f"{pretty} tinh chỉnh (mô hình 15 lớp, chấm trên ảnh lá)",
                     "family": "Học sâu", "f1_mean": float(np.mean(leaf_scores)), "f1_std": float(np.std(leaf_scores)),
                     "key": name})
    return rows


def per_class_table(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    ids = list(range(len(taxonomy.V2_CLASS_KEYS)))
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
    return [
        {"key": key, "name_vi": name_of(key), "precision": float(precision[i]), "recall": float(recall[i]),
         "f1": float(f1[i]), "support": int(support[i])}
        for i, key in enumerate(taxonomy.V2_CLASS_KEYS)
    ]


def source_report(index: pd.DataFrame, rows: np.ndarray, y_true: np.ndarray, probabilities: np.ndarray) -> list[dict]:
    """Kết quả theo từng nguồn ảnh, kèm số dự đoán rơi vào lớp của nguồn còn lại."""
    report = []
    sources = index["source"].to_numpy()[rows]
    prediction = probabilities.argmax(1)
    for source, label in SOURCE_NAMES.items():
        mask = sources == source
        own = np.array([CLASS_IDS[key] for key in taxonomy.classes_of_source(source)])
        restricted = own[probabilities[mask][:, own].argmax(1)]
        report.append({
            "source": source, "name": label, "n": int(mask.sum()),
            "accuracy": float((prediction[mask] == y_true[mask]).mean()),
            "f1_macro": float(f1_score(y_true[mask], prediction[mask], labels=own, average="macro", zero_division=0)),
            "outside_source": int((~np.isin(prediction[mask], own)).sum()),
            "accuracy_within_source": float((restricted == y_true[mask]).mean()),
        })
    return report


def cross_source_anthracnose(index: pd.DataFrame, labels: np.ndarray) -> dict | None:
    """Thán thư là lớp duy nhất có ở cả hai nguồn. Bỏ ảnh thán thư của một nguồn khỏi huấn luyện rồi xem mô hình

    (mạng đóng băng + hồi quy logistic) có còn nhận ra thán thư ở nguồn đó không - phép đo trực tiếp nhất hiện có
    về việc đổi kiểu ảnh.
    """
    for backbone in ("dinov2_vits14", "convnext_tiny"):
        path = embed.embedding_path(backbone)
        if path.exists() and len(np.load(path, mmap_mode="r")) == len(index):
            features = np.load(path)
            break
    else:
        return None
    kept = (index["status"] == "keep").to_numpy()
    dev = (index["split"] == "dev").to_numpy()
    anthracnose = labels == CLASS_IDS["anthracnose"]
    sources = index["source"].to_numpy()
    result = {"backbone": PRETTY[backbone], "directions": []}
    for held_out in (taxonomy.SOURCE_FIELD, taxonomy.SOURCE_LEAF):
        target = kept & anthracnose & (sources == held_out)
        train = dev & ~target
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(features[train], labels[train])
        prediction = model.predict(features[target])
        counts = pd.Series(prediction).value_counts()
        result["directions"].append({
            "held_out": held_out, "held_out_name": SOURCE_NAMES[held_out], "n": int(target.sum()),
            "recall": float((prediction == CLASS_IDS["anthracnose"]).mean()),
            "most_confused": [
                {"key": taxonomy.V2_CLASS_KEYS[int(i)], "name_vi": name_of(taxonomy.V2_CLASS_KEYS[int(i)]), "count": int(c)}
                for i, c in counts.items() if int(i) != CLASS_IDS["anthracnose"]
            ][:3],
        })
    return result


# --- Các phép thử cần GPU -------------------------------------------------------------------------------------

def perturbations():
    """Các kiểu hỏng ảnh thường gặp khi chụp ngoài vườn, mỗi kiểu ba mức."""
    import torch
    import torch.nn.functional as F

    def blur(sigma: float):
        radius = int(3 * sigma) | 1
        grid = torch.arange(-radius, radius + 1, dtype=torch.float32)
        kernel = torch.exp(-(grid**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()

        def apply(x):
            k = kernel.to(x.device)
            x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
            return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
        return apply

    def noise(sigma: float):
        def apply(x):
            generator = torch.Generator(device=x.device).manual_seed(0)
            return x + sigma * torch.randn(x.shape, device=x.device, generator=generator)
        return apply

    def jpeg(q: int):
        def apply(x):
            arrays = (x.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            out = [cv2.imdecode(cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)[:, :, ::-1]
                   for a in arrays]
            return torch.from_numpy(np.stack(out).copy()).to(x.device).permute(0, 3, 1, 2).float() / 255
        return apply

    def cast(strength: float):
        def apply(x):
            gains = torch.tensor([1 + strength, 1.0, 1 - strength], device=x.device).view(1, 3, 1, 1)
            return x * gains
        return apply

    def lowres(side: int):
        def apply(x):
            small = F.interpolate(x, size=(side, side), mode="area")
            return F.interpolate(small, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return apply

    levels = ("nhẹ", "vừa", "nặng")
    return [
        ("dark", "Thiếu sáng", "độ sáng còn 70% / 50% / 35%", [lambda x, f=f: x * f for f in (0.7, 0.5, 0.35)]),
        ("bright", "Cháy sáng", "độ sáng x1,3 / x1,6 / x2,0", [lambda x, f=f: x * f for f in (1.3, 1.6, 2.0)]),
        ("blur", "Ảnh nhòe", "Gauss sigma 1 / 2 / 3,5 px trên ảnh 320 px", [blur(s) for s in (1.0, 2.0, 3.5)]),
        ("noise", "Nhiễu hạt", "nhiễu Gauss sigma 0,03 / 0,06 / 0,10", [noise(s) for s in (0.03, 0.06, 0.10)]),
        ("jpeg", "Nén JPEG mạnh", "chất lượng 40 / 20 / 10", [jpeg(q) for q in (40, 20, 10)]),
        ("cast", "Ám màu", "lệch đỏ - xanh 10% / 20% / 30%", [cast(s) for s in (0.10, 0.20, 0.30)]),
        ("lowres", "Độ phân giải thấp", "thu về 160 / 112 / 80 px rồi phóng lại", [lowres(s) for s in (160, 112, 80)]),
    ], levels


def gpu_tests(backbone: str, cache, test_rows: np.ndarray, y_test: np.ndarray, temperature: float) -> dict:
    import torch
    import torch.nn.functional as F

    from durian_leaf.deep import export, finetune

    checkpoint = torch.load(data.DEEP_DIR / f"final_{backbone}.pt", map_location="cpu", weights_only=False)
    train_config = finetune.TrainConfig(**checkpoint["config"])
    model, mean, std = finetune.build_model(train_config, len(taxonomy.V2_CLASS_KEYS), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    size = train_config.eval_size

    tests, levels = perturbations()
    baseline = finetune.predict_logits(model, cache, test_rows, mean, std, size).argmax(1)
    robustness = {"baseline": float((baseline == y_test).mean()), "tests": []}
    for key, label, detail, functions in tests:
        entry = {"key": key, "label": label, "detail": detail, "levels": []}
        for level, function in zip(levels, functions):
            prediction = finetune.predict_logits(model, cache, test_rows, mean, std, size, transform=function).argmax(1)
            entry["levels"].append({"label": level, "accuracy": float((prediction == y_test).mean())})
        robustness["tests"].append(entry)
        print(f"   {label}: " + ", ".join(f"{l['label']} {l['accuracy']:.3f}" for l in entry["levels"]), flush=True)

    # Phép thử che vùng: che 20% số ô mà bản đồ chú ý cho điểm cao nhất, so với che 20% ô ngẫu nhiên.
    wrapper = export.ServingModel(model, mean, std).cuda().eval()
    generator = torch.Generator(device="cuda").manual_seed(0)
    drops_top, drops_random, flips_top, flips_random = [], [], [], []
    with torch.no_grad():
        for start in range(0, len(test_rows), 32):
            x = finetune._batch_to_float(cache, test_rows[start : start + 32], "cuda")
            logits, class_map = wrapper(x)
            probabilities = F.softmax(logits / temperature, dim=1)
            predicted = probabilities.argmax(1)
            chosen = torch.arange(len(x), device="cuda")
            attention = class_map[chosen, predicted].clamp(min=0).flatten(1)
            cells = attention.shape[1]
            side = int(cells**0.5)
            k = max(1, round(ATTENTION_FRACTION * cells))
            top = torch.zeros_like(attention).scatter_(1, attention.topk(k, dim=1).indices, 1.0)
            random_order = torch.rand(attention.shape, device="cuda", generator=generator).argsort(1)[:, :k]
            random_mask = torch.zeros_like(attention).scatter_(1, random_order, 1.0)
            fill = x.mean(dim=(2, 3), keepdim=True)
            for mask, drops, flips in ((top, drops_top, flips_top), (random_mask, drops_random, flips_random)):
                pixels = F.interpolate(mask.view(-1, 1, side, side), size=x.shape[-2:], mode="nearest")
                masked_logits, _ = wrapper(x * (1 - pixels) + fill * pixels)
                masked = F.softmax(masked_logits / temperature, dim=1)
                drops.append((probabilities[chosen, predicted] - masked[chosen, predicted]).cpu().numpy())
                flips.append((masked.argmax(1) != predicted).cpu().numpy())
    attention_test = {
        "fraction": ATTENTION_FRACTION, "n": int(len(test_rows)),
        "drop_top": float(np.concatenate(drops_top).mean()), "drop_random": float(np.concatenate(drops_random).mean()),
        "flip_top": float(np.concatenate(flips_top).mean()), "flip_random": float(np.concatenate(flips_random).mean()),
    }
    del model, wrapper
    torch.cuda.empty_cache()
    return {"robustness": robustness, "attention": attention_test}


def onnx_parity(cache, test_rows: np.ndarray, reference_logits: np.ndarray, limit: int = 300) -> dict | None:
    """Tệp ONNX mà web dùng có cho cùng kết quả với mô hình PyTorch đã chấm điểm không."""
    path = config.MODELS_DIR / "durian_v2.onnx"
    if not path.exists():
        return None
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rows = test_rows[:limit]
    outputs = []
    for row in rows:
        x = (cache[row].transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
        logits = session.run(["logits"], {"image": np.concatenate([x, x[:, :, :, ::-1]])})[0]
        outputs.append(logits.mean(0))
    outputs = np.stack(outputs)
    return {
        "n": int(len(rows)),
        "same_top1": float((outputs.argmax(1) == reference_logits[: len(rows)].argmax(1)).mean()),
        "mean_abs_logit_diff": float(np.abs(outputs - reference_logits[: len(rows)]).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbone", required=True, help="mạng của mô hình cuối (đã có final_<mạng>.pt)")
    parser.add_argument("--target", type=float, default=0.98, help="độ chính xác mục tiêu của nhóm được chấp nhận")
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()

    index = data.load_index()
    cache = data.load_cache(index)
    labels = data.labels_array(index)
    is_leaf = (index["source"] == taxonomy.SOURCE_LEAF).to_numpy()
    kept = (index["status"] == "keep").to_numpy()
    dev_rows = np.flatnonzero((index["split"] == "dev").to_numpy())
    test_rows = np.flatnonzero((index["split"] == "test").to_numpy())
    y_test = labels[test_rows]

    # 1. Kiểm định chéo ------------------------------------------------------------------------------------
    cv_rows = collect_cv(labels, is_leaf)
    for row in cv_rows:
        row["selected"] = row.get("key") == args.backbone and row["track"] == "all15"

    # 2. Nhiệt độ và ngưỡng, chỉ từ dự đoán ngoài fold -----------------------------------------------------
    loaded = load_oof(args.backbone)
    if loaded is None:
        raise SystemExit(f"Chưa đủ 5 fold của {args.backbone}: chạy scripts/04_finetune_cv.py trước.")
    oof_rows, oof_logits, _ = loaded
    y_oof = labels[oof_rows]
    temperature = metrics.fit_temperature(oof_logits, y_oof)
    oof_probabilities = metrics.softmax(oof_logits, temperature)
    threshold = metrics.choose_threshold(oof_probabilities, y_oof, args.target)
    oof_selective = metrics.selective(oof_probabilities, y_oof, threshold)
    oof_summary = metrics.summary(y_oof, oof_logits.argmax(1))
    print(f"Ngoài fold: macro-F1 {oof_summary['f1_macro']:.4f}  T = {temperature:.3f}  ngưỡng = {threshold:.2f} "
          f"(độ phủ {oof_selective['coverage']:.3f}, đúng {oof_selective['accuracy']:.4f})")

    # 3. Tập kiểm thử, một lần -----------------------------------------------------------------------------
    test_logits = np.load(data.DEEP_DIR / f"test_final_{args.backbone}.npy")
    probabilities = metrics.softmax(test_logits, temperature)
    prediction = probabilities.argmax(1)
    test_summary = metrics.summary(y_test, prediction)
    intervals = metrics.bootstrap_ci(y_test, prediction)
    ece_before, bins_before = metrics.ece(metrics.softmax(test_logits, 1.0), y_test)
    ece_after, bins = metrics.ece(probabilities, y_test)
    test_selective = metrics.selective(probabilities, y_test, threshold)
    curve = [metrics.selective(probabilities, y_test, float(t)) for t in np.arange(0.30, 0.991, 0.05)]
    matrix = confusion_matrix(y_test, prediction, labels=list(range(len(taxonomy.V2_CLASS_KEYS))))
    print(f"Kiểm thử ({len(test_rows)} ảnh): accuracy {test_summary['accuracy']:.4f}  macro-F1 {test_summary['f1_macro']:.4f}")

    test_block = {
        "n": int(len(test_rows)), **test_summary,
        "accuracy_ci": list(intervals["accuracy"]), "f1_macro_ci": list(intervals["f1_macro"]),
        "per_class": per_class_table(y_test, prediction),
        "confusion": {"labels": list(taxonomy.V2_CLASS_KEYS), "names": [name_of(k) for k in taxonomy.V2_CLASS_KEYS],
                      "matrix": matrix.tolist()},
        "by_source": source_report(index, test_rows, y_test, probabilities),
    }
    fold_logits = [data.DEEP_DIR / f"test_ft_{args.backbone}_f{fold}.npy" for fold in range(data.N_FOLDS)]
    if all(path.exists() for path in fold_logits):
        ensemble = np.mean([np.load(path) for path in fold_logits], axis=0).argmax(1)
        test_block["ensemble_of_folds"] = metrics.summary(y_test, ensemble)

    # 4. So với SVM trên đúng các ảnh lá kiểm thử ----------------------------------------------------------
    classical_path = data.DEEP_DIR / "classical_leaf.npz"
    if classical_path.exists():
        classical = np.load(classical_path, allow_pickle=False)
        leaf_classes = [str(key) for key in classical["classes"]]
        leaf_rows = classical["rows_test"]
        position = {row: i for i, row in enumerate(test_rows)}
        where = np.array([position[row] for row in leaf_rows])
        y_leaf = labels[leaf_rows]
        deep_prediction = prediction[where]
        # Macro lấy trên đúng 6 lớp lá (cùng định nghĩa với cột "6 lớp lá" của kiểm định chéo): mô hình 15 lớp
        # đoán một ảnh lá sang lớp ngoài vườn thì bị tính là sai, nhưng không thêm lớp vào trung bình.
        leaf_block = {"n": int(len(leaf_rows)), "deep": metrics.summary(y_leaf, deep_prediction, labels=LEAF_IDS),
                      "classical": []}
        for model_key, label in (("svm", "SVM (RBF)"), ("logistic", "Hồi quy logistic"), ("hist", "Gradient Boosting")):
            if f"test_{model_key}" not in classical:
                continue
            classical_prediction = np.array([CLASS_IDS[leaf_classes[i]] for i in classical[f"test_{model_key}"]])
            entry = {"key": model_key, "model": label, **metrics.summary(y_leaf, classical_prediction, labels=LEAF_IDS)}
            test_result = metrics.mcnemar_exact(deep_prediction == y_leaf, classical_prediction == y_leaf)
            entry["mcnemar"] = {"only_deep_right": test_result["only_a_right"],
                                "only_classical_right": test_result["only_b_right"], "p_value": test_result["p_value"]}
            leaf_block["classical"].append(entry)
        test_block["leaf6"] = leaf_block

    # 5. Các phép thử bổ sung ------------------------------------------------------------------------------
    evidence_extra: dict = {}
    if not args.skip_gpu:
        evidence_extra.update(gpu_tests(args.backbone, cache, test_rows, y_test, temperature))
    cross = cross_source_anthracnose(index, labels)
    parity = onnx_parity(cache, test_rows, test_logits)

    # Ngưỡng chất lượng ảnh: phân vị trên ảnh phát triển.
    measured = [quality.measure(np.asarray(cache[row])) for row in dev_rows]
    sharpness = np.array([m["sharpness"] for m in measured])
    brightness = np.array([m["brightness"] for m in measured])
    quality_limits = {
        "min_side": 224,
        "sharpness_min": float(np.percentile(sharpness, 1)),
        "brightness_min": float(np.percentile(brightness, 0.5)),
        "brightness_max": float(np.percentile(brightness, 99.5)),
    }

    # 6. Ghi kết quả ---------------------------------------------------------------------------------------
    usable = index.loc[kept]
    field = index.loc[(index["source"] == taxonomy.SOURCE_FIELD)]
    leaked = field.groupby("md5")["orig_split"].nunique()
    sizes = usable.groupby("group").size()
    per_class = (
        usable.groupby(["label", "source", "split"]).size().unstack("split", fill_value=0).reset_index()
    )
    datasets = {prepare.LEAF.key: prepare.LEAF, prepare.FIELD.key: prepare.FIELD}
    evidence = {
        "generated": date.today().isoformat(),
        "model": {"backbone": args.backbone, "name": f"{PRETTY.get(args.backbone, args.backbone)} tinh chỉnh, 15 lớp"},
        "data": {
            "sources": [
                {"key": key, "name": SOURCE_NAMES[key], "title": datasets[key].title, "doi": datasets[key].doi,
                 "page": datasets[key].page, "license": datasets[key].license,
                 "files": int((index["source"] == key).sum()), "images": int((usable["source"] == key).sum()),
                 "classes": len(taxonomy.classes_of_source(key))}
                for key in SOURCE_NAMES
            ],
            "split": {
                "total_files": int(len(index)), "used": int(len(usable)), "dev": int(len(dev_rows)),
                "test": int(len(test_rows)), "folds": data.N_FOLDS,
                "dropped_exact_duplicates": int((index["status"] == "drop_exact_duplicate").sum()),
                "dropped_label_conflicts": int((index["status"] == "drop_label_conflict").sum()),
                "groups": int(len(sizes)), "multi_image_groups": int((sizes > 1).sum()),
                "near_duplicate_bits": data.NEAR_DUP_BITS,
                "official_split_leaks": int((leaked > 1).sum()),
                "rule": "Ảnh trùng MD5 chỉ giữ một bản. Ảnh gần trùng (dHash 64 bit lệch tối đa "
                        f"{data.NEAR_DUP_BITS} bit) luôn nằm cùng một phía của phép chia. Mỗi nguồn: 20% nhóm làm tập "
                        "kiểm thử, 80% còn lại chia 5 fold phân tầng theo lớp.",
            },
            "per_class": [
                {"key": record["label"], "name_vi": name_of(record["label"]), "source": record["source"],
                 "dev": int(record.get("dev", 0)), "test": int(record.get("test", 0))}
                for record in per_class.to_dict("records")
            ],
        },
        "cv": cv_rows,
        "oof": {"n": int(len(oof_rows)), **oof_summary},
        "test": test_block,
        "calibration": {"temperature": temperature, "ece_before": ece_before, "ece_after": ece_after, "bins": bins,
                        "bins_before": bins_before},
        "selective": {"threshold": threshold, "target": args.target, "oof": oof_selective, "test": test_selective,
                      "curve": curve},
        **evidence_extra,
        "cross_source": cross,
        "onnx_parity": parity,
        "quality_limits": quality_limits,
        "limits": [
            "Tập kiểm thử lấy từ chính hai bộ dữ liệu dùng để huấn luyện (cùng vùng, cùng người chụp); con số ở đây "
            "chưa phải kết quả thử nghiệm tại vườn của doanh nghiệp.",
            "14 trong 15 lớp chỉ có ở một nguồn ảnh, nên mô hình có thể dựa một phần vào kiểu ảnh thay vì triệu "
            "chứng; phép thử chéo nguồn cho lớp thán thư cho biết mức độ.",
            "Không có lớp \"không phải sầu riêng\" hay \"bệnh khác\": ảnh nào cũng được xếp vào một trong 15 lớp. "
            "Ngưỡng tin cậy chỉ chặn được một phần các trường hợp này.",
            "Nhãn của bộ Vĩnh Long được dùng nguyên như tác giả công bố; hai lớp (canker, stem blight) không nêu tác "
            "nhân gây bệnh và ảnh cho thấy triệu chứng trên lá.",
            "Lớp thời tiết là hệ luật đặt theo tài liệu khuyến nông, chưa hiệu chỉnh bằng số liệu dịch bệnh thực tế "
            "và không tham gia vào xác suất của mô hình ảnh.",
            "Công cụ hỗ trợ ra quyết định, không thay cán bộ bảo vệ thực vật và không kê thuốc.",
        ],
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=1), encoding="utf-8")
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_rows).drop(columns=["key"], errors="ignore").to_csv(
        config.TABLES_DIR / "model_comparison_cv.csv", index=False, encoding="utf-8")
    pd.DataFrame(test_block["per_class"]).to_csv(config.TABLES_DIR / "test_per_class.csv", index=False, encoding="utf-8")
    pd.DataFrame(matrix, index=taxonomy.V2_CLASS_KEYS, columns=taxonomy.V2_CLASS_KEYS).to_csv(
        config.TABLES_DIR / "test_confusion_matrix.csv", encoding="utf-8")

    card = {
        "name": evidence["model"]["name"], "backbone": embed.BACKBONES[args.backbone][0], "input_size": data.CACHE_SIZE,
        "classes": list(taxonomy.V2_CLASS_KEYS), "temperature": temperature, "accept_threshold": threshold,
        "accept_policy": {
            "target_accuracy": args.target,
            "text": f"Chỉ kết luận tự động khi xác suất cao nhất từ {threshold:.0%} trở lên. Trên dự đoán ngoài fold, "
                    f"nhóm vượt ngưỡng này đúng {oof_selective['accuracy']:.1%} và chiếm {oof_selective['coverage']:.0%} "
                    f"số ảnh; trên tập kiểm thử là {test_selective['accuracy']:.1%} và {test_selective['coverage']:.0%}.",
        },
        "quality_limits": quality_limits,
        "headline": {
            "n_classes": len(taxonomy.V2_CLASS_KEYS), "n_images": int(len(usable)), "n_test": int(len(test_rows)),
            "test_accuracy": test_summary["accuracy"], "test_accuracy_ci": list(intervals["accuracy"]),
            "test_f1_macro": test_summary["f1_macro"], "coverage": test_selective["coverage"],
            "selective_accuracy": test_selective["accuracy"], "cv_f1_macro": oof_summary["f1_macro"],
        },
        "trained": date.today().isoformat(), "threads": 4,
    }
    (config.MODELS_DIR / "durian_v2.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Đã ghi reports/evidence.json, reports/tables/*.csv và models/durian_v2.json")


if __name__ == "__main__":
    main()

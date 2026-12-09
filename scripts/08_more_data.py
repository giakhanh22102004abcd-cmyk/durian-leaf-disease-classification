"""Bước 8 - thêm bộ ảnh thứ ba (DurianLDD): mô hình có dùng được ở vườn lạ không, và học thêm có giúp không.

Các lệnh, chạy theo thứ tự:

``prepare``
    Tải, kiểm SHA-256, giải nén DurianLDD; dựng chỉ mục riêng (loại ảnh trùng với dữ liệu bản 2) và bộ đệm.
``eval --checkpoint data/processed/deep/final_convnext_tiny.pt --name v2``
    Chạy một mô hình đã có trên mọi ảnh nó chưa học (với mô hình bản 2: cả DurianLDD là vườn lạ).
``train --name ... --sources mendeley_v5,vinhlong[,durianldd] --recipe base|field [--classes 15|16] [--holdout]``
    Huấn luyện với đúng siêu tham số của bản 2 (12 epoch, lr 1,5e-4, lô 16, ảnh 256 / 320), chỉ đổi dữ liệu
    và cách tăng cường. ``--holdout`` giữ lại fold 0 của bản 2 và tập val của DurianLDD để chọn nhiệt độ và
    ngưỡng; không có ``--holdout`` là mô hình triển khai. Logit của mọi ảnh không dùng để học được lưu lại.
``report``
    Bảng so sánh mọi lần chạy, ghi ``reports/more_data.json``.

Không lần chạy nào chọn gì dựa trên tập kiểm thử: cách làm mới được chọn bằng kết quả ở vườn lạ (DurianLDD với
mô hình chưa học nó; bộ Mendeley với mô hình chưa học Mendeley) và trên phần giữ lại của ``--holdout``.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import onnxruntime  # noqa: F401, I001 - trên Windows phải nạp TRƯỚC scikit-learn (lệnh robust nạp bước 6)
import numpy as np
import pandas as pd

from durian_leaf import config
from durian_leaf.deep import data, external, metrics, prepare, taxonomy

CLASSES_15 = tuple(taxonomy.V2_CLASS_KEYS)
CLASSES_16 = CLASSES_15 + ("psyllid",)
RUN_DIR = data.DEEP_DIR / "more_data"


def classes_for(n: int) -> tuple[str, ...]:
    return CLASSES_16 if n == 16 else CLASSES_15


def cmd_prepare(args) -> None:
    for key in args.source:
        src = external.SOURCES[key]
        if not any(src.raw_dir.rglob("*.jp*g")):
            zip_path = prepare.download(src.dataset)
            (prepare.extract_field if src.resized else prepare.extract_leaf)(zip_path, src.raw_dir)
        index = external.load_index(refresh=True, source=key)
        print(f"== {key}")
        print(index.groupby(["status", "split"]).size().to_string())
        print(index[index["status"] == "keep"].groupby(["split", "label"]).size().unstack(0).to_string())
        external.load_cache(index, refresh=args.refresh_cache, source=key)
        print(f"Bộ đệm: {src.cache_path}")


def _predict_rest(model, mean, std, size, index, cache, trained: np.ndarray, classes, name: str, extra: dict) -> None:
    from durian_leaf.deep import finetune

    rows = np.flatnonzero((index["status"] == "keep").to_numpy() & ~trained)
    logits = finetune.predict_logits(model, cache, rows, mean, std, size)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUN_DIR / f"{name}.npz", rows=rows, logits=logits, classes=np.array(classes),
                        trained=np.flatnonzero(trained))
    (RUN_DIR / f"{name}.json").write_text(json.dumps(extra, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu logit của {len(rows)} ảnh chưa học -> {RUN_DIR / name}.npz")


def cmd_eval(args) -> None:
    import torch

    from durian_leaf.deep import finetune

    index, cache = external.combined()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    train_config = finetune.TrainConfig(**checkpoint["config"])
    classes = tuple(checkpoint["classes"])
    model, mean, std = finetune.build_model(train_config, len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    trained = (index["source"].isin([taxonomy.SOURCE_LEAF, taxonomy.SOURCE_FIELD]) & (index["split"] == "dev")).to_numpy()
    meta_path = RUN_DIR / f"{args.name}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {
        "sources": ["mendeley_v5", "vinhlong"], "recipe": "field" if train_config.field_aug else "base"}
    meta["checkpoint"] = str(args.checkpoint)
    if "n_train_by_source" in meta:                     # mô hình của bước này: dựng lại đúng tập đã học
        sources = meta["sources"]
        labels_ok = index["label"].isin(classes).to_numpy()
        v2_dev = (index["split"] == "dev").to_numpy()
        ext_dev = index["split"].isin(["train", "val"] if not meta.get("holdout") else ["train"]).to_numpy()
        if meta.get("holdout"):
            v2_dev &= (index["fold"] != 0).to_numpy()
        trained = index["source"].isin(sources).to_numpy() & labels_ok & (v2_dev | ext_dev)
    _predict_rest(model, mean, std, train_config.eval_size, index, cache, trained, classes, args.name, meta)


def cmd_train(args) -> None:
    import torch

    from durian_leaf.deep import export, finetune

    index, cache = external.combined()
    classes = classes_for(args.classes)
    sources = args.sources.split(",")
    labels = index["label"].map({key: i for i, key in enumerate(classes)}).fillna(-1).astype(int).to_numpy()
    in_train = index["source"].isin(sources).to_numpy() & (labels >= 0)
    v2_dev = (index["split"] == "dev").to_numpy()
    ldd_dev = index["split"].isin(["train", "val"]).to_numpy() & index["source"].isin(list(external.SOURCES)).to_numpy()
    if args.holdout:
        v2_dev &= (index["fold"] != 0).to_numpy()
        ldd_dev &= (index["split"] == "train").to_numpy()
    trained = in_train & (v2_dev | ldd_dev)
    train_rows = np.flatnonzero(trained)
    counts = index.loc[trained].groupby(["source"]).size().to_dict()
    lean = args.lean == "on" or (args.lean == "auto" and finetune.gpu_is_shared())
    train_config = finetune.TrainConfig(
        backbone="convnext_tiny", epochs=args.epochs, train_size=256, eval_size=320, batch_size=16, lr=1.5e-4,
        seed=args.seed, grad_checkpointing=lean, field_aug=args.recipe == "field",
    )
    print(f"== {args.name}: {len(train_rows)} ảnh học {counts}, {len(classes)} lớp, cách tăng cường '{args.recipe}'"
          + (" (chế độ gọn bộ nhớ)" if lean else ""), flush=True)
    model, mean, std, history, _ = finetune.train_one(train_config, cache, labels, train_rows, None, len(classes))
    extra = {"sources": sources, "recipe": args.recipe, "holdout": bool(args.holdout), "classes": list(classes),
             "n_train": int(len(train_rows)), "n_train_by_source": counts,
             "config": finetune.config_dict(train_config), "history": history}
    _predict_rest(model, mean, std, train_config.eval_size, index, cache, trained, classes, args.name, extra)
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "classes": list(classes),
                "config": finetune.config_dict(train_config), "history": history}, RUN_DIR / f"{args.name}.pt")
    if args.export:
        path = export.export_onnx(model, mean, std, train_config.eval_size, config.MODELS_DIR / f"{args.export}.onnx")
        print(f"Đã xuất {path} ({path.stat().st_size / 1e6:.1f} MB)")


def cmd_robust(args) -> None:
    """Độ bền với ảnh hỏng (cùng bảy kiểu, ba mức như bước 6) trên tập test bản 2, cho một mô hình đã lưu."""
    import importlib.util
    from pathlib import Path

    import torch

    from durian_leaf.deep import finetune

    spec = importlib.util.spec_from_file_location("evaluate06", Path(__file__).with_name("06_evaluate.py"))
    evaluate06 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate06)
    index, cache = external.combined()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    train_config = finetune.TrainConfig(**checkpoint["config"])
    classes = list(checkpoint["classes"])
    model, mean, std = finetune.build_model(train_config, len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    rows = np.flatnonzero(((index["split"] == "test") & (index["status"] == "keep")
                           & index["source"].isin([taxonomy.SOURCE_LEAF, taxonomy.SOURCE_FIELD])).to_numpy())
    y = index["label"].iloc[rows].map({k: i for i, k in enumerate(classes)}).to_numpy()
    size = train_config.eval_size
    base = finetune.predict_logits(model, cache, rows, mean, std, size).argmax(1)
    result = {"baseline": float((base == y).mean()), "tests": []}
    tests, levels = evaluate06.perturbations()
    for key, label, detail, functions in tests:
        accs = [float((finetune.predict_logits(model, cache, rows, mean, std, size, transform=f).argmax(1) == y).mean())
                for f in functions]
        result["tests"].append({"key": key, "label": label, "detail": detail, "accuracy": accs})
        print(f"   {label}: " + " / ".join(f"{a * 100:.1f}%" for a in accs), flush=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / f"{args.name}_robust.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_figure(args) -> None:
    """Hình cho README: tỉ lệ gọi đúng theo kiểu ảnh, bản 2 so với bản 3 (đọc ``reports/more_data.json``)."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("figures07", Path(__file__).with_name("07_figures.py"))
    fig07 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig07)
    results = json.loads((config.PROJECT_ROOT / "reports" / "more_data.json").read_text(encoding="utf-8"))
    rows = (("Lá chụp cận trên cây (Mendeley)", "v2_test_leaf"), ("Ảnh ngoài vườn Vĩnh Long", "v2_test_field"),
            ("Lá trên cây chụp xa (DurianLDD)", "ldd_test_shared"), ("Lá hái đặt trên nền trơn (VNDurLeaf)", "vndurleaf_test"))
    series = (("Bản 2", args.old, fig07.SOFT), ("Bản 3", args.new, fig07.BLUE))
    fig07.style()
    fig, ax = fig07.canvas(7.6, 3.9, "Bản 3 gọi đúng cả hai kiểu ảnh mới mà bản 2 gọi sai",
                           "Tỉ lệ gọi đúng trên ảnh kiểm thử chưa từng thấy lúc học, theo kiểu ảnh", left=0.37,
                           right=0.95, bottom=0.55, top=1.0)
    height = 0.36
    for s, (label, name, colour) in enumerate(series):
        for r, (_, key) in enumerate(rows):
            value = results[name][key]["accuracy"]
            y = r + (s - 0.5) * (height + 0.04)
            ax.barh(y, value, height=height, color=colour, edgecolor="white", linewidth=2)
            ax.text(value + 0.012, y, fig07.pct(value), va="center", fontsize=9.5,
                    color=fig07.INK if s else fig07.MUTED, fontweight="semibold" if s else "normal")
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    handles = [fig07.plt.Rectangle((0, 0), 1, 1, color=colour) for _, _, colour in series]
    ax.legend(handles, [label for label, _, _ in series], loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0))
    fig07.save(fig, "vuon_la.png")


# --- Báo cáo -----------------------------------------------------------------------------------------------

def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _block(probabilities: np.ndarray, y: np.ndarray, classes, threshold: float) -> dict:
    from sklearn.metrics import f1_score

    predicted = probabilities.argmax(1)
    confident = probabilities.max(1) >= threshold
    present = sorted(set(y.tolist()))
    return {
        "n": int(len(y)),
        "accuracy": float((predicted == y).mean()),
        "macro_f1": float(f1_score(y, predicted, labels=present, average="macro")),
        "coverage": float(confident.mean()),
        "accuracy_accepted": float((predicted[confident] == y[confident]).mean()) if confident.any() else None,
        "per_class_recall": {classes[c]: float((predicted[y == c] == c).mean()) for c in present},
    }


def _bootstrap_ci(correct: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = correct[rng.integers(0, len(correct), size=(n_boot, len(correct)))].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def cmd_card(args) -> None:
    """Thẻ mô hình cho web: nhiệt độ và ngưỡng lấy từ lần ``--holdout``, số liệu lấy trên tập test của mọi nguồn."""
    from datetime import date

    from sklearn.metrics import f1_score

    index, _ = external.combined()
    final, held = np.load(RUN_DIR / f"{args.final}.npz"), np.load(RUN_DIR / f"{args.holdout}.npz")
    classes = [str(c) for c in final["classes"]]
    class_id = {key: i for i, key in enumerate(classes)}

    def labelled(saved):
        sub = index.iloc[saved["rows"]]
        return sub, sub["label"].map(class_id).fillna(-1).astype(int).to_numpy()

    sub_h, y_h = labelled(held)
    keep_h = (sub_h["split"].isin(["dev", "val"]).to_numpy()) & (y_h >= 0)
    temperature = metrics.fit_temperature(held["logits"][keep_h], y_h[keep_h])
    probabilities_h = _softmax(held["logits"][keep_h] / temperature)
    threshold = metrics.choose_threshold(probabilities_h, y_h[keep_h], args.target)
    ece_before = metrics.ece(_softmax(held["logits"][keep_h]), y_h[keep_h])[0]
    ece_after = metrics.ece(probabilities_h, y_h[keep_h])[0]
    held_sel = metrics.selective(probabilities_h, y_h[keep_h], threshold)

    sub, y = labelled(final)
    test = (sub["split"] == "test").to_numpy() & (y >= 0)
    probabilities = _softmax(final["logits"][test] / temperature)
    yt, predicted = y[test], probabilities.argmax(1)
    correct = predicted == yt
    selective = metrics.selective(probabilities, yt, threshold)
    by_source = {}
    for source in sub["source"].unique():
        mask = (sub["source"].to_numpy()[test] == source)
        by_source[source] = {"n": int(mask.sum()), "accuracy": float(correct[mask].mean())}
    v2_card = json.loads((config.MODELS_DIR / "durian_v2.json").read_text(encoding="utf-8"))
    sources = json.loads((RUN_DIR / f"{args.final}.json").read_text(encoding="utf-8"))["sources"]
    used = index["source"].isin(sources).to_numpy() & (index["status"] == "keep").to_numpy() & index["label"].isin(classes).to_numpy()
    card = {
        "name": f"ConvNeXt-Tiny tinh chỉnh, {len(classes)} lớp, {len(sources)} bộ ảnh",
        "backbone": v2_card["backbone"], "input_size": v2_card["input_size"], "classes": classes,
        "temperature": temperature, "accept_threshold": threshold,
        "accept_policy": {
            "target_accuracy": args.target,
            "text": (f"Chỉ kết luận tự động khi xác suất cao nhất từ {threshold * 100:.0f}% trở lên. Trên phần ảnh giữ lại "
                     f"để hiệu chỉnh, nhóm vượt ngưỡng đúng {held_sel['accuracy'] * 100:.1f}% và chiếm "
                     f"{held_sel['coverage'] * 100:.0f}% số ảnh; trên tập kiểm thử là {selective['accuracy'] * 100:.1f}% và "
                     f"{selective['coverage'] * 100:.0f}%."),
        },
        "calibration": {"fitted_on": "fold 0 của bản 2 + tập val của các bộ thêm (mô hình --holdout)",
                        "n": int(keep_h.sum()), "ece_before": ece_before, "ece_after": ece_after},
        "quality_limits": v2_card["quality_limits"],
        "headline": {
            "n_classes": len(classes), "n_images": int(used.sum()), "n_test": int(test.sum()),
            "test_accuracy": float(correct.mean()), "test_accuracy_ci": _bootstrap_ci(correct),
            "test_f1_macro": float(f1_score(yt, predicted, average="macro")),
            "coverage": selective["coverage"], "selective_accuracy": selective["accuracy"],
            "by_source": by_source,
        },
        "sources": sources,
        "trained": date.today().isoformat(),
        "threads": v2_card.get("threads", 4),
    }
    out = config.MODELS_DIR / f"{args.out}.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: card[k] for k in ("temperature", "accept_threshold", "headline")}, indent=1, ensure_ascii=False))
    print(f"Ghi {out}")


def cmd_report(args) -> None:
    index, _ = external.combined()
    v2_card = json.loads((config.MODELS_DIR / "durian_v2.json").read_text(encoding="utf-8"))
    results = {}
    for path in sorted(RUN_DIR.glob("*.npz")):
        name = path.stem
        saved = np.load(path)
        rows, logits, classes = saved["rows"], saved["logits"], [str(c) for c in saved["classes"]]
        meta = json.loads((RUN_DIR / f"{name}.json").read_text(encoding="utf-8"))
        class_id = {key: i for i, key in enumerate(classes)}
        sub = index.iloc[rows]
        y = sub["label"].map(class_id).fillna(-1).astype(int).to_numpy()
        source, split = sub["source"].to_numpy(), sub["split"].to_numpy()

        if meta.get("holdout"):                     # nhiệt độ và ngưỡng chọn trên phần giữ lại, không phải tập test
            held = ((split == "dev") | (split == "val")) & (y >= 0)
            temperature = metrics.fit_temperature(logits[held], y[held])          # cùng quy tắc với bản 2
            threshold = metrics.choose_threshold(_softmax(logits[held] / temperature), y[held], 0.98)
        else:
            temperature, threshold = float(v2_card["temperature"]), float(v2_card["accept_threshold"])
        probabilities = _softmax(logits / temperature)

        def select(mask):
            mask = mask & (y >= 0)
            return _block(probabilities[mask], y[mask], classes, threshold) if mask.sum() else None

        shared = np.isin(sub["label"].to_numpy(), external.SHARED_KEYS)
        entry = {"meta": {k: meta.get(k) for k in ("sources", "recipe", "holdout", "n_train", "n_train_by_source")},
                 "temperature": temperature, "threshold": threshold,
                 "v2_test": select((split == "test") & np.isin(source, [taxonomy.SOURCE_LEAF, taxonomy.SOURCE_FIELD])),
                 "v2_test_leaf": select((split == "test") & (source == taxonomy.SOURCE_LEAF)),
                 "v2_test_leaf_shared": select((split == "test") & (source == taxonomy.SOURCE_LEAF) & shared),
                 "v2_test_field": select((split == "test") & (source == taxonomy.SOURCE_FIELD)),
                 "ldd_test_shared": select((split == "test") & (source == external.SOURCE) & shared),
                 "ldd_test": select((split == "test") & (source == external.SOURCE)),
                 "ldd_all_shared": select((source == external.SOURCE) & shared),
                 **{f"{key}_test": select((split == "test") & (source == key)) for key in external.SOURCES
                    if key != external.SOURCE},
                 **{f"{key}_all": select(source == key) for key in external.SOURCES if key != external.SOURCE},
                 "holdout_v2_fold0": select((split == "dev")) if meta.get("holdout") else None,
                 "holdout_ldd_val": select((split == "val")) if meta.get("holdout") else None}
        psyllid = (sub["label"] == "psyllid").to_numpy()
        if "psyllid" not in class_id and psyllid.any():            # mô hình không biết lớp này: có dám nhận không?
            top = probabilities[psyllid].max(1)
            entry["psyllid_unknown"] = {"n": int(psyllid.sum()), "accepted": float((top >= threshold).mean()),
                                        "predicted": pd.Series(probabilities[psyllid].argmax(1)).map(
                                            dict(enumerate(classes))).value_counts().head(5).to_dict()}
        results[name] = entry
        line = [f"{name:<28}"]
        for key in ("v2_test", "v2_test_leaf_shared", "ldd_test_shared", "ldd_all_shared", "ldd_test",
                    "vndurleaf_test", "vndurleaf_all"):
            block = entry[key]
            line.append(f"{key} {block['accuracy']*100:5.1f}%" if block else f"{key}   -  ")
        print("  ".join(line))
    out = config.PROJECT_ROOT / "reports" / "more_data.json"
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Ghi {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", nargs="+", default=list(external.SOURCES))
    p.add_argument("--refresh-cache", action="store_true")
    p = sub.add_parser("eval")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", required=True)
    p = sub.add_parser("train")
    p.add_argument("--name", required=True)
    p.add_argument("--sources", default="mendeley_v5,vinhlong,durianldd")
    p.add_argument("--recipe", choices=("base", "field"), default="field")
    p.add_argument("--classes", type=int, choices=(15, 16), default=16)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lean", choices=("auto", "on", "off"), default="on")
    p.add_argument("--export", default="", help="tên tệp ONNX trong models/ (bỏ trống: không xuất)")
    p = sub.add_parser("robust")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", required=True)
    p = sub.add_parser("figure")
    p.add_argument("--old", default="v2")
    p.add_argument("--new", default="F_all_field")
    p = sub.add_parser("card")
    p.add_argument("--final", required=True)
    p.add_argument("--holdout", required=True)
    p.add_argument("--out", default="durian_v3")
    p.add_argument("--target", type=float, default=0.98)
    sub.add_parser("report")
    args = parser.parse_args()
    {"prepare": cmd_prepare, "eval": cmd_eval, "train": cmd_train, "robust": cmd_robust, "card": cmd_card, "figure": cmd_figure, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()

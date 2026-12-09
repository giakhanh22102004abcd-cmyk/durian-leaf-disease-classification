"""Giai đoạn B - tinh chỉnh toàn bộ mạng, kiểm định chéo 5 fold theo nhóm ảnh gần trùng.

Mỗi fold huấn luyện một mô hình trên 4/5 tập phát triển với số epoch cố định, rồi ghi logit của 1/5 còn lại
(ngoài fold). Chạy lại sẽ bỏ qua các fold đã xong, nên có thể dừng và chạy tiếp.

Logit trên tập kiểm thử của từng mô hình fold cũng được lưu lại (để sau này dựng tổ hợp 5 mô hình mà không
phải huấn luyện lại), nhưng **không** thước đo nào trên tập kiểm thử được tính hay in ra ở script này.

Đầu ra (``data/processed/deep/``): ``oof_ft_<mạng>_f<k>.npz``, ``test_ft_<mạng>_f<k>.npy``,
``hist_ft_<mạng>_f<k>.json``.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch
from sklearn.metrics import f1_score

from durian_leaf.deep import data, finetune, taxonomy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(data.N_FOLDS)))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-size", type=int, default=288)
    parser.add_argument("--eval-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--lean", choices=("auto", "on", "off"), default="auto",
        help="chế độ gọn bộ nhớ GPU (gradient không đổi, chậm hơn một chút); auto: bật khi GPU đang bị dùng chung",
    )
    parser.add_argument("--tag", default="", help="hậu tố tên tệp khi thử một cấu hình khác")
    parser.add_argument(
        "--scope", choices=("all", "leaf"), default="all",
        help="all: 15 lớp, hai nguồn; leaf: chỉ 6 lớp lá của bộ Mendeley (để so trực tiếp với SVM thủ công)",
    )
    args = parser.parse_args()

    index = data.load_index()
    cache = data.load_cache(index)
    folds = index["fold"].to_numpy()
    if args.scope == "leaf":
        class_keys = taxonomy.classes_of_source(taxonomy.SOURCE_LEAF)
        in_scope = (index["source"] == taxonomy.SOURCE_LEAF).to_numpy()
    else:
        class_keys = taxonomy.V2_CLASS_KEYS
        in_scope = np.ones(len(index), dtype=bool)
    labels = index["label"].map({key: i for i, key in enumerate(class_keys)}).fillna(-1).astype(int).to_numpy()
    dev = (index["split"] == "dev").to_numpy() & in_scope
    test_rows = np.flatnonzero((index["split"] == "test").to_numpy() & in_scope)
    name = args.backbone + (f"-{args.tag}" if args.tag else "") + ("-leaf" if args.scope == "leaf" else "")

    scores = []
    for fold in args.folds:
        oof_path = data.DEEP_DIR / f"oof_ft_{name}_f{fold}.npz"
        if oof_path.exists():
            saved = np.load(oof_path)
            score = f1_score(labels[saved["rows"]], saved["logits"].argmax(1), average="macro")
            print(f"== {name} fold {fold}: đã có, macro-F1 = {score:.4f}", flush=True)
            scores.append(score)
            continue
        train_rows = np.flatnonzero(dev & (folds != fold))
        val_rows = np.flatnonzero(dev & (folds == fold))
        lean = args.lean == "on" or (args.lean == "auto" and finetune.gpu_is_shared())
        config = finetune.TrainConfig(
            backbone=args.backbone, epochs=args.epochs, train_size=args.train_size, eval_size=args.eval_size,
            batch_size=args.batch_size, lr=args.lr, seed=42 + fold, grad_checkpointing=lean,
        )
        print(
            f"== {name} fold {fold}: {len(train_rows)} ảnh huấn luyện, {len(val_rows)} ảnh kiểm định"
            + (" (chế độ gọn bộ nhớ)" if lean else ""),
            flush=True,
        )
        model, mean, std, history, val_logits = finetune.train_one(
            config, cache, labels, train_rows, val_rows, len(class_keys)
        )
        test_logits = finetune.predict_logits(model, cache, test_rows, mean, std, config.eval_size)
        np.savez_compressed(oof_path, rows=val_rows, logits=val_logits, classes=np.array(class_keys))
        np.save(data.DEEP_DIR / f"test_ft_{name}_f{fold}.npy", test_logits)
        (data.DEEP_DIR / f"hist_ft_{name}_f{fold}.json").write_text(
            json.dumps({"config": finetune.config_dict(config), "history": history}, indent=1), encoding="utf-8"
        )
        scores.append(history[-1]["val_f1_macro"])
        del model
        torch.cuda.empty_cache()
    if scores:
        print(f"== {name}: macro-F1 CV = {np.mean(scores):.4f} ± {np.std(scores):.4f} trên {len(scores)} fold")


if __name__ == "__main__":
    main()

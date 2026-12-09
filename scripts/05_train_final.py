"""Bước 5 - huấn luyện mô hình triển khai trên toàn bộ tập phát triển, với cấu hình đã chọn bằng kiểm định chéo.

Không có tập kiểm định ở bước này: số epoch và mọi siêu tham số giữ nguyên như lúc kiểm định chéo, nên không
có quyết định nào dựa vào tập kiểm thử. Trọng số EMA được lưu lại, logit trên tập kiểm thử được ghi ra tệp
(không tính thước đo nào - việc đó thuộc về ``06_evaluate.py``), rồi mô hình được xuất sang ONNX.

Đầu ra: ``data/processed/deep/final_<mạng>.pt``, ``test_final_<mạng>.npy``, ``models/durian_v2.onnx``.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch

from durian_leaf import config
from durian_leaf.deep import data, export, finetune, taxonomy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-size", type=int, default=288)
    parser.add_argument("--eval-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--lean", choices=("auto", "on", "off"), default="auto",
        help="chế độ gọn bộ nhớ GPU (gradient không đổi, chậm hơn một chút); auto: bật khi GPU đang bị dùng chung",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    index = data.load_index()
    cache = data.load_cache(index)
    labels = data.labels_array(index)
    dev_rows = np.flatnonzero((index["split"] == "dev").to_numpy())
    test_rows = np.flatnonzero((index["split"] == "test").to_numpy())
    lean = args.lean == "on" or (args.lean == "auto" and finetune.gpu_is_shared())
    train_config = finetune.TrainConfig(
        backbone=args.backbone, epochs=args.epochs, train_size=args.train_size, eval_size=args.eval_size,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed, grad_checkpointing=lean,
    )
    print(
        f"== Mô hình cuối {args.backbone}: {len(dev_rows)} ảnh phát triển, {args.epochs} epoch"
        + (" (chế độ gọn bộ nhớ)" if lean else ""),
        flush=True,
    )
    model, mean, std, history, _ = finetune.train_one(
        train_config, cache, labels, dev_rows, None, len(taxonomy.V2_CLASS_KEYS)
    )
    test_logits = finetune.predict_logits(model, cache, test_rows, mean, std, train_config.eval_size)
    np.save(data.DEEP_DIR / f"test_final_{args.backbone}.npy", test_logits)
    torch.save(
        {"state_dict": model.state_dict(), "mean": mean, "std": std, "classes": list(taxonomy.V2_CLASS_KEYS),
         "config": finetune.config_dict(train_config), "history": history},
        data.DEEP_DIR / f"final_{args.backbone}.pt",
    )
    (data.DEEP_DIR / f"hist_final_{args.backbone}.json").write_text(
        json.dumps({"config": finetune.config_dict(train_config), "history": history}, indent=1), encoding="utf-8"
    )
    onnx_path = export.export_onnx(model, mean, std, train_config.eval_size, config.MODELS_DIR / "durian_v2.onnx")
    print(f"Đã xuất {onnx_path.relative_to(config.PROJECT_ROOT)} ({onnx_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

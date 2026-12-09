"""Giai đoạn A - học máy trên đặc trưng học sâu: mạng đóng băng + hồi quy logistic, kiểm định chéo 5 fold.

Với mỗi mạng: trích vector đặc trưng một lần cho mọi ảnh, rồi trên 5 fold của tập phát triển (``dev``) thử
vài giá trị C và ghi macro-F1 trung bình ± độ lệch chuẩn. Tập kiểm thử không được đụng tới ở bước này.

Đầu ra:
- ``data/processed/deep/emb_<mạng>.npy``: vector đặc trưng (bộ đệm);
- ``data/processed/deep/oof_frozen_<mạng>.npz``: xác suất ngoài fold ở C tốt nhất;
- ``reports/tables/stage_a_frozen_cv.csv``.
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from durian_leaf import config
from durian_leaf.deep import data, embed, taxonomy

C_GRID = (0.03, 0.1, 0.3, 1.0)


def make_classifier(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))


def cross_validate(features: np.ndarray, labels: np.ndarray, folds: np.ndarray, rows: np.ndarray, n_classes: int):
    """Trả về ``(bảng theo C, xác suất ngoài fold ở C tốt nhất, C tốt nhất)`` trên các dòng ``rows``."""
    records, best = [], (None, -1.0, None)
    for c in C_GRID:
        oof = np.zeros((len(rows), n_classes), dtype=np.float32)
        scores, accuracies = [], []
        for fold in range(data.N_FOLDS):
            train, val = rows[folds[rows] != fold], rows[folds[rows] == fold]
            model = make_classifier(c).fit(features[train], labels[train])
            probabilities = np.zeros((len(val), n_classes), dtype=np.float32)
            probabilities[:, model.classes_] = model.predict_proba(features[val])
            oof[np.isin(rows, val)] = probabilities
            prediction = probabilities.argmax(1)
            scores.append(f1_score(labels[val], prediction, average="macro"))
            accuracies.append(float((prediction == labels[val]).mean()))
        records.append(
            {"C": c, "cv_f1_macro_mean": np.mean(scores), "cv_f1_macro_std": np.std(scores),
             "cv_accuracy_mean": np.mean(accuracies)}
        )
        if np.mean(scores) > best[1]:
            best = (c, float(np.mean(scores)), oof)
    return pd.DataFrame(records), best[2], best[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbones", nargs="*", default=list(embed.BACKBONES))
    parser.add_argument("--batch-size", type=int, default=64, help="giảm xuống khi GPU ít bộ nhớ")
    args = parser.parse_args()

    index = data.load_index()
    cache = data.load_cache(index)
    labels = data.labels_array(index)
    folds = index["fold"].to_numpy()
    dev_rows = np.flatnonzero((index["split"] == "dev").to_numpy())
    leaf_rows = dev_rows[(index["source"] == taxonomy.SOURCE_LEAF).to_numpy()[dev_rows]]

    summary = []
    for name in args.backbones:
        print(f"== {name}: trích đặc trưng", flush=True)
        features = embed.load_or_extract(name, cache, batch_size=args.batch_size)
        for track, rows in (("15 lớp, hai nguồn", dev_rows), ("6 lớp lá", leaf_rows)):
            table, oof, best_c = cross_validate(features, labels, folds, rows, len(taxonomy.V2_CLASS_KEYS))
            best = table.loc[table["C"] == best_c].iloc[0]
            print(
                f"   {track}: C = {best_c:g}  macro-F1 CV = {best['cv_f1_macro_mean']:.4f} "
                f"± {best['cv_f1_macro_std']:.4f}",
                flush=True,
            )
            summary.append(
                {"backbone": name, "track": track, "dim": features.shape[1], "best_C": best_c,
                 **best.drop("C").to_dict()}
            )
            if track.startswith("15"):
                np.savez_compressed(data.DEEP_DIR / f"oof_frozen_{name}.npz", rows=rows, probs=oof, C=best_c)
            else:
                np.savez_compressed(data.DEEP_DIR / f"oof_frozen_leaf_{name}.npz", rows=rows, probs=oof, C=best_c)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = config.TABLES_DIR / "stage_a_frozen_cv.csv"
    pd.DataFrame(summary).to_csv(out, index=False, encoding="utf-8")
    print(f"Đã ghi {out.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

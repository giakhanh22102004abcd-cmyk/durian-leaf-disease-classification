"""Mốc so sánh - học máy cổ điển trên 674 đặc trưng ảnh thủ công (cách làm của phiên bản 1).

Chạy trên đúng các ảnh lá và đúng 5 fold mà các mô hình học sâu dùng, để hai cách tiếp cận được so trên cùng
một phép chia. Ba mô hình: SVM nhân RBF, hồi quy logistic, Gradient Boosting theo histogram; siêu tham số chọn
bằng macro-F1 kiểm định chéo. Dự đoán trên tập kiểm thử được lưu lại cho bước đánh giá cuối, không in ra ở đây.

Cần scikit-image (xem ``requirements-train.txt``); không cần PyTorch.

Đầu ra: ``data/processed/deep/classical_leaf.npz``, ``reports/tables/classical_leaf_cv.csv``.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from durian_leaf import config
from durian_leaf.deep import data, taxonomy
from durian_leaf.features import load_or_compute

MODELS = {
    "SVM (RBF)": [
        ({"C": c}, lambda c=c: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, gamma="scale", random_state=42)))
        for c in (1.0, 3.0, 10.0, 30.0)
    ],
    "Logistic Regression": [
        ({"C": c}, lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)))
        for c in (0.01, 0.1, 1.0)
    ],
    "Hist Gradient Boosting": [
        ({"learning_rate": lr}, lambda lr=lr: HistGradientBoostingClassifier(
            learning_rate=lr, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0, random_state=42))
        for lr in (0.05, 0.1)
    ],
}


def main() -> None:
    index = data.load_index()
    leaf = index.loc[index["source"] == taxonomy.SOURCE_LEAF].reset_index(drop=False)   # cột "index" = dòng gốc
    features = load_or_compute(
        leaf[["path", "md5"]], dataset_dir=config.RAW_DIR,
        cache_path=config.PROCESSED_DIR / "handcrafted_leaf_v5.npz", n_jobs=5,
    )
    class_keys = taxonomy.classes_of_source(taxonomy.SOURCE_LEAF)
    labels = leaf["label"].map({key: i for i, key in enumerate(class_keys)}).to_numpy()
    dev = (leaf["split"] == "dev").to_numpy()
    test = (leaf["split"] == "test").to_numpy()
    folds = leaf["fold"].to_numpy()

    records, saved = [], {"rows_dev": leaf["index"].to_numpy()[dev], "rows_test": leaf["index"].to_numpy()[test]}
    for label, candidates in MODELS.items():
        best = None
        for params, build in candidates:
            oof = np.full(len(leaf), -1)
            scores = []
            for fold in range(data.N_FOLDS):
                train, val = dev & (folds != fold), dev & (folds == fold)
                model = build().fit(features[train], labels[train])
                oof[val] = model.predict(features[val])
                scores.append(f1_score(labels[val], oof[val], average="macro"))
            print(f"   {label} {params}: macro-F1 CV = {np.mean(scores):.4f} ± {np.std(scores):.4f}", flush=True)
            if best is None or np.mean(scores) > best["mean"]:
                best = {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "params": params,
                        "build": build, "oof": oof[dev]}
        final = best["build"]().fit(features[dev], labels[dev])
        key = label.split(" ")[0].lower()
        saved[f"oof_{key}"] = best["oof"]
        saved[f"test_{key}"] = final.predict(features[test])
        records.append(
            {"model": label, "best_params": str(best["params"]), "cv_f1_macro_mean": best["mean"],
             "cv_f1_macro_std": best["std"], "n_features": features.shape[1]}
        )
    np.savez_compressed(data.DEEP_DIR / "classical_leaf.npz", classes=np.array(class_keys), **saved)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(config.TABLES_DIR / "classical_leaf_cv.csv", index=False, encoding="utf-8")
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()

"""Thước đo và phép kiểm định dùng ở bước đánh giá. Chỉ cần NumPy, SciPy và scikit-learn.

- ``summary``: accuracy, macro precision / recall / F1.
- ``bootstrap_ci``: khoảng tin cậy 95% bằng lấy mẫu lại có hoàn lại trên các ảnh kiểm thử.
- ``mcnemar_exact``: hai mô hình trên cùng một tập ảnh có khác nhau thật không.
- ``fit_temperature`` / ``ece``: hiệu chỉnh xác suất bằng một hệ số nhiệt độ và đo sai số hiệu chỉnh.
- ``choose_threshold`` / ``selective``: ngưỡng chấp nhận tự động và đánh đổi độ phủ - độ chính xác.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def summary(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> dict[str, float]:
    """Accuracy và các chỉ số macro.

    ``labels`` cố định tập lớp lấy trung bình. Cần khi chấm một mô hình nhiều lớp trên một phần dữ liệu chỉ có
    vài lớp (ví dụ mô hình 15 lớp trên ảnh của 6 lớp lá): nếu bỏ trống, scikit-learn lấy trung bình trên mọi lớp
    xuất hiện trong nhãn thật *hoặc* dự đoán, nên mỗi lớp ngoài phạm vi bị đoán nhầm một lần sẽ góp thêm một
    số 0 vào trung bình. Với ``labels``, dự đoán ra ngoài phạm vi vẫn bị tính là sai (làm giảm recall của lớp
    thật) nhưng không làm đổi số lớp lấy trung bình.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_resamples: int = 2000, seed: int = 42, level: float = 0.95
) -> dict[str, tuple[float, float]]:
    """Khoảng tin cậy phân vị của accuracy và macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accuracy, f1 = np.empty(n_resamples), np.empty(n_resamples)
    for i in range(n_resamples):
        sample = rng.integers(0, n, n)
        accuracy[i] = (y_true[sample] == y_pred[sample]).mean()
        f1[i] = f1_score(y_true[sample], y_pred[sample], average="macro", zero_division=0)
    low, high = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return {
        "accuracy": (float(np.percentile(accuracy, low)), float(np.percentile(accuracy, high))),
        "f1_macro": (float(np.percentile(f1, low)), float(np.percentile(f1, high))),
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Kiểm định McNemar chính xác (nhị thức hai phía) trên các ảnh mà đúng một trong hai mô hình đoán đúng."""
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    discordant = only_a + only_b
    p_value = float(binomtest(only_a, discordant, 0.5).pvalue) if discordant else 1.0
    return {"only_a_right": only_a, "only_b_right": only_b, "p_value": p_value}


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    probabilities = softmax(logits, temperature)
    return float(-np.log(probabilities[np.arange(len(labels)), labels] + 1e-12).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Hệ số nhiệt độ T > 0 làm nhỏ nhất NLL của ``softmax(logits / T)``."""
    result = minimize_scalar(lambda log_t: nll(logits, labels, float(np.exp(log_t))), bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(result.x))


def ece(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> tuple[float, list[dict]]:
    """Sai số hiệu chỉnh kỳ vọng (ECE) và bảng các khoảng tin cậy không rỗng."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total, bins = 0.0, []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if not inside.any():
            continue
        gap = abs(correct[inside].mean() - confidence[inside].mean())
        total += gap * inside.mean()
        bins.append(
            {"low": float(low), "high": float(high), "confidence": float(confidence[inside].mean()),
             "accuracy": float(correct[inside].mean()), "count": int(inside.sum())}
        )
    return float(total), bins


def selective(probabilities: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Độ phủ và độ chính xác khi chỉ chấp nhận dự đoán có xác suất cao nhất từ ``threshold``."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    accepted = confidence >= threshold
    return {
        "threshold": float(threshold),
        "coverage": float(accepted.mean()),
        "accuracy": float(correct[accepted].mean()) if accepted.any() else float("nan"),
        "rejected_accuracy": float(correct[~accepted].mean()) if (~accepted).any() else None,
        "accepted": int(accepted.sum()),
        "rejected": int((~accepted).sum()),
        "accepted_errors": int((accepted & ~correct).sum()),
    }


def choose_threshold(
    probabilities: np.ndarray, labels: np.ndarray, target: float, floor: float = 0.5, step: float = 0.01
) -> float:
    """Ngưỡng nhỏ nhất (không dưới ``floor``) để nhóm được chấp nhận đạt độ chính xác ``target``.

    Nếu không ngưỡng nào đạt, trả về ngưỡng cho độ chính xác cao nhất.
    """
    grid = np.arange(floor, 0.995, step)
    results = [selective(probabilities, labels, float(t)) for t in grid]
    for result in results:
        if result["accepted"] and result["accuracy"] >= target:
            return round(result["threshold"], 2)
    best = max((r for r in results if r["accepted"]), key=lambda r: r["accuracy"])
    return round(best["threshold"], 2)

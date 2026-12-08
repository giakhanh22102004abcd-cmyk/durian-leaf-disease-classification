"""Thước đo đánh giá: hiệu chỉnh, ngưỡng chấp nhận, khoảng tin cậy, McNemar."""

from __future__ import annotations

import numpy as np

from durian_leaf.deep import metrics


def synthetic(n=4000, k=5, scale=3.0, seed=0):
    """Logit có xác suất thật đã biết: nhãn được rút đúng theo softmax(logit thật)."""
    rng = np.random.default_rng(seed)
    true_logits = rng.normal(0, scale, (n, k))
    probabilities = metrics.softmax(true_logits)
    labels = np.array([rng.choice(k, p=p) for p in probabilities])
    return true_logits, labels


def test_temperature_scaling_recovers_the_true_temperature():
    true_logits, labels = synthetic()
    overconfident = true_logits * 2.5                       # mô hình tự tin gấp 2,5 lần mức đúng
    temperature = metrics.fit_temperature(overconfident, labels)
    assert abs(temperature - 2.5) < 0.25
    before, _ = metrics.ece(metrics.softmax(overconfident), labels)
    after, bins = metrics.ece(metrics.softmax(overconfident, temperature), labels)
    assert after < before / 3 and after < 0.03
    assert sum(b["count"] for b in bins) == len(labels)
    assert metrics.nll(overconfident, labels, temperature) < metrics.nll(overconfident, labels, 1.0)


def test_ece_is_zero_for_perfect_and_large_for_confidently_wrong():
    labels = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[labels]
    assert metrics.ece(perfect, labels)[0] == 0.0
    wrong = np.eye(3)[(labels + 1) % 3]
    assert metrics.ece(wrong, labels)[0] == 1.0


def test_threshold_is_the_smallest_one_reaching_the_target():
    true_logits, labels = synthetic(seed=1)
    probabilities = metrics.softmax(true_logits)
    base = metrics.selective(probabilities, labels, 0.0)
    assert base["coverage"] == 1.0 and base["rejected_accuracy"] is None
    threshold = metrics.choose_threshold(probabilities, labels, target=0.95)
    chosen = metrics.selective(probabilities, labels, threshold)
    assert chosen["accuracy"] >= 0.95 and chosen["coverage"] < 1.0
    assert chosen["accepted"] + chosen["rejected"] == len(labels)
    assert chosen["rejected_accuracy"] < chosen["accuracy"]
    if threshold > 0.5:
        assert metrics.selective(probabilities, labels, threshold - 0.01)["accuracy"] < 0.95
    # Mục tiêu không với tới: trả về ngưỡng tốt nhất có thể thay vì báo lỗi.
    assert 0.5 <= metrics.choose_threshold(probabilities, labels, target=1.01) <= 0.99
    # Mô hình đã đủ tốt: ngưỡng dừng ở mức sàn.
    assert metrics.choose_threshold(np.eye(5)[labels], labels, target=0.98) == 0.5


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(3)
    y_true = rng.integers(0, 4, 600)
    y_pred = np.where(rng.random(600) < 0.85, y_true, (y_true + 1) % 4)
    summary = metrics.summary(y_true, y_pred)
    intervals = metrics.bootstrap_ci(y_true, y_pred, n_resamples=300)
    for name in ("accuracy", "f1_macro"):
        low, high = intervals[name]
        assert low < summary[name] < high and high - low < 0.1


def test_mcnemar_counts_discordant_pairs():
    a = np.array([True] * 30 + [False] * 5 + [True] * 50 + [False] * 15)
    b = np.array([False] * 30 + [True] * 5 + [True] * 50 + [False] * 15)
    result = metrics.mcnemar_exact(a, b)
    assert (result["only_a_right"], result["only_b_right"]) == (30, 5) and result["p_value"] < 0.001
    assert metrics.mcnemar_exact(a, a)["p_value"] == 1.0


def test_macro_over_fixed_labels_counts_stray_predictions_as_errors_only():
    """Mô hình nhiều lớp chấm trên phần dữ liệu ít lớp: đoán ra ngoài phạm vi là sai, không thêm lớp vào trung bình."""
    y_true = np.array([0] * 10 + [1] * 10)
    y_pred = y_true.copy()
    y_pred[0] = 7                                   # một ảnh bị đoán sang lớp không có trong phần dữ liệu này
    loose = metrics.summary(y_true, y_pred)
    fixed = metrics.summary(y_true, y_pred, labels=[0, 1])
    assert loose["accuracy"] == fixed["accuracy"] == 0.95
    assert loose["f1_macro"] < 0.67                 # lớp 7 góp một số 0 vào trung bình của ba lớp
    assert 0.97 < fixed["f1_macro"] < 0.98          # (18/19 + 1) / 2
    assert fixed["recall_macro"] == 0.95

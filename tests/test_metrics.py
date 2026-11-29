"""Unit tests for src/metrics.py with values worked out by hand."""
import math

import pytest

from src.metrics import (at_k_metrics, best_f1_threshold, slice_metrics,
                         threshold_for_alert_budget, threshold_for_recall)

# Ranked by score: 0.8 (fraud), 0.4 (legit), 0.35 (fraud), 0.1 (legit).
Y = [0, 0, 1, 1]
SCORE = [0.1, 0.4, 0.35, 0.8]


def test_best_f1_threshold():
    # F1 by threshold: 0.8 -> 0.667, 0.4 -> 0.5, 0.35 -> 0.8, 0.1 -> 0.667.
    assert best_f1_threshold(Y, SCORE) == pytest.approx(0.35)


def test_threshold_for_recall():
    # Recall by threshold: 0.8 -> 0.5, 0.4 -> 0.5, 0.35 -> 1.0, 0.1 -> 1.0.
    assert threshold_for_recall(Y, SCORE, 0.5) == pytest.approx(0.8)
    assert threshold_for_recall(Y, SCORE, 1.0) == pytest.approx(0.35)


@pytest.mark.parametrize("budget, threshold, n_flagged", [
    (1, 0.9, 1),
    (2, 0.9, 1),    # 0.8 is tied twice: flagging it would make 3 alerts > 2
    (3, 0.8, 3),
    (10, 0.1, 5),   # budget larger than the data: flag everything
])
def test_threshold_for_alert_budget_is_a_hard_cap(budget, threshold, n_flagged):
    score = [0.9, 0.8, 0.8, 0.7, 0.1]
    t = threshold_for_alert_budget(score, budget)
    assert t == pytest.approx(threshold)
    assert sum(s >= t for s in score) == n_flagged <= max(budget, 0)


@pytest.mark.parametrize("k, expected_tp", [
    (1, 1.0),   # only 0.9 (fraud)
    (2, 1.5),   # 0.9 (fraud) + 1 slot from the tied 0.8 pair (fraud rate 1/2)
    (3, 2.0),   # 0.9 + both tied 0.8 rows (one fraud)
    (5, 3.0),   # everything
])
def test_at_k_metrics_averages_over_the_tied_block(k, expected_tp):
    y = [1, 1, 0, 0, 1]
    score = [0.9, 0.8, 0.8, 0.7, 0.1]
    m = at_k_metrics(y, score, k)
    assert m["expected_tp"] == pytest.approx(expected_tp)
    assert m["precision_at_k"] == pytest.approx(expected_tp / k)
    assert m["recall_at_k"] == pytest.approx(expected_tp / 3)


def test_at_k_metrics_on_a_binary_score_gives_the_block_fraud_rate():
    # A rule flags 4 rows (2 fraud) as 1.0: precision@2 is the block's rate.
    m = at_k_metrics([1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0], 2)
    assert m["precision_at_k"] == pytest.approx(0.5)
    assert m["tied_block_at_cutoff"] == 4


def test_slice_metrics_values():
    m = slice_metrics(Y, SCORE, threshold=0.35)
    # Average precision: recall 0.5 at precision 1, recall 1.0 at precision 2/3.
    assert m["pr_auc"] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert m["fraud_rate_pct"] == pytest.approx(50.0)
    assert m["pr_auc_lift"] == pytest.approx((0.5 + 1 / 3) / 0.5)
    assert m["roc_auc"] == pytest.approx(0.75)  # 3 of 4 fraud/legit pairs ordered right
    assert (m["tp"], m["fp"], m["flagged"]) == (2, 1, 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(0.8)


def test_random_scorer_has_lift_near_one():
    # Constant score: average precision equals the base rate, so lift is 1.
    m = slice_metrics([0] * 9 + [1], [0.5] * 10, threshold=0.9)
    assert m["pr_auc_lift"] == pytest.approx(1.0)
    assert m["flagged"] == 0 and math.isnan(m["precision"]) and m["f1"] == 0.0


def test_single_class_slice_is_rejected():
    with pytest.raises(ValueError):
        slice_metrics([0, 0, 0], [0.1, 0.2, 0.3], threshold=0.5)

"""Metrics shared by training (Phase 5) and evaluation (Phase 6).

PR-AUC is computed as average precision (sklearn's step-wise estimate).
Because PR-AUC scales with the base rate (a random scorer's PR-AUC equals the
fraud rate), every slice also reports PR-AUC lift = PR-AUC / fraud rate, which
makes slices with different base rates comparable.
"""
import math

import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)


def threshold_for_alert_budget(score, max_alerts: int) -> float:
    """Lowest score threshold that flags at most `max_alerts` rows.

    Rows tied at the boundary are either all flagged or all left out, so the
    budget is a hard cap (tree models produce many tied scores)."""
    score = np.asarray(score, dtype=float)
    if max_alerts <= 0:
        raise ValueError("max_alerts must be positive")
    if max_alerts >= len(score):
        return float(score.min())
    t = np.sort(score)[::-1][max_alerts - 1]
    if (score >= t).sum() > max_alerts:
        above = score[score > t]
        t = above.min() if len(above) else np.nextafter(t, np.inf)
    return float(t)


def at_k_metrics(y, score, k: int) -> dict:
    """Tie-aware precision@k and recall@k: the expected values if ties at the
    cutoff were broken at random.

    Rows scored strictly above the k-th highest score count in full. The
    block of rows tied with the k-th score fills the remaining slots, each
    slot counting as that block's fraud rate. Without this, the result would
    depend on the arbitrary order of tied rows (tree models and binary rules
    produce large tied blocks)."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    n_fraud = int(y.sum())
    k = min(int(k), len(score))
    if k <= 0 or n_fraud == 0:
        raise ValueError("need k > 0 and at least one fraud")
    kth = np.sort(score)[::-1][k - 1]
    above, tied = score > kth, score == kth
    remaining = k - int(above.sum())
    expected_tp = float(y[above].sum() + remaining * y[tied].mean())
    return {"k": k, "expected_tp": expected_tp,
            "precision_at_k": expected_tp / k, "recall_at_k": expected_tp / n_fraud,
            "tied_block_at_cutoff": int(tied.sum())}


def threshold_for_recall(y, score, target: float) -> float:
    """Highest score threshold whose recall is at least `target`."""
    _, recall, thresholds = precision_recall_curve(y, score)
    ok = np.flatnonzero(recall[:-1] >= target)  # recall falls as threshold rises
    return float(thresholds[ok.max()])


def best_f1_threshold(y, score) -> float:
    """Score threshold that maximises F1 (flag when score >= threshold)."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    p, r = precision[:-1], recall[:-1]  # the last PR point has no threshold
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return float(thresholds[int(np.argmax(f1))])


def slice_metrics(y, score, threshold: float) -> dict:
    """Threshold-free and at-threshold metrics for one slice of rows."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    n, n_fraud = len(y), int(y.sum())
    if n_fraud == 0 or n_fraud == n:
        raise ValueError("slice needs both classes")
    fraud_rate = n_fraud / n
    pr_auc = float(average_precision_score(y, score))
    flagged = score >= threshold
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / n_fraud
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {
        "rows": n,
        "fraud": n_fraud,
        "fraud_rate_pct": 100 * fraud_rate,
        "pr_auc": pr_auc,
        "pr_auc_lift": pr_auc / fraud_rate,
        "roc_auc": float(roc_auc_score(y, score)),
        "threshold": threshold,
        "flagged": tp + fp,
        "tp": tp,
        "fp": fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

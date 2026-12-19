"""Metrics for a rare-event problem. Fraud (Class = 1) is always the positive class."""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)

# Illustrative cost model, not a bank's real figures: each alert is reviewed
# by an analyst at REVIEW_COST dollars; a caught fraud saves its amount.
REVIEW_COST = 5.0


def net_savings(y, flagged, amount, review_cost=REVIEW_COST):
    caught = amount[(y == 1) & flagged].sum()
    return float(caught - review_cost * flagged.sum())


def best_threshold(y, score, amount, review_cost=REVIEW_COST):
    """Threshold that maximises net savings (chosen on validation data only)."""
    grid = np.unique(np.quantile(score, np.linspace(0.90, 0.99999, 400)))
    vals = [net_savings(y, score >= t, amount, review_cost) for t in grid]
    i = int(np.argmax(vals))
    return float(grid[i])


def recall_at_fpr(y, score, fpr=0.001):
    """Share of fraud caught when only `fpr` of legitimate transactions may be flagged."""
    t = np.quantile(score[y == 0], 1 - fpr)
    return float((score[y == 1] > t).mean())


def at_threshold(y, score, amount, t):
    flagged = score >= t
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": t, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": float(precision), "recall": float(recall),
        "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "false_positive_rate": float(fp / (fp + tn)),
        "alerts": int(tp + fp),
        "fraud_amount_caught": float(amount[(y == 1) & flagged].sum()),
        "fraud_amount_total": float(amount[y == 1].sum()),
        "net_savings": net_savings(y, flagged, amount),
    }


def bootstrap_ci(y, score, fn=average_precision_score, n=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if y[s].sum() == 0:
            continue
        vals.append(fn(y[s], score[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summary(y, score, amount, t):
    lo, hi = bootstrap_ci(y, score)
    out = {
        "pr_auc": float(average_precision_score(y, score)),
        "pr_auc_ci95": [lo, hi],
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_fpr_0.1pct": recall_at_fpr(y, score, 0.001),
    }
    out.update(at_threshold(y, score, amount, t))
    return out


def pr_curve(y, score):
    p, r, _ = precision_recall_curve(y, score)
    return p, r

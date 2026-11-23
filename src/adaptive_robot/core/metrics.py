"""Binary classification metrics matching the paper's classification report."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """AUROC via the rank (Mann-Whitney U) formulation, no sklearn needed."""

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.size != y_score.size:
        raise ValueError("y_true and y_score must have equal length")
    pos = y_true == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score, kind="mergesort")
    scores = y_score[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and scores[j] == scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0  # 1-based average ranks
        i = j

    rank_sum_pos = float(ranks[pos].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def classification_report(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
    labels: Sequence[int] = (0, 1),
) -> Dict[str, float]:
    """Return precision/recall/F1, support, macro and weighted averages and AUROC."""

    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have equal length")

    per_class = {}
    for label in labels:
        tp = int(np.sum((y_true == label) & (y_pred == label)))
        fp = int(np.sum((y_true != label) & (y_pred == label)))
        fn = int(np.sum((y_true == label) & (y_pred != label)))
        support = int(np.sum(y_true == label))
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class[int(label)] = {
            "precision": precision, "recall": recall, "f1": f1, "support": support,
        }

    n = int(y_true.size)
    supports = [c["support"] for c in per_class.values()]
    macro = {
        key: float(np.mean([c[key] for c in per_class.values()]))
        for key in ("precision", "recall", "f1")
    }
    weighted = {
        key: _safe_div(
            sum(c[key] * c["support"] for c in per_class.values()), sum(supports)
        )
        for key in ("precision", "recall", "f1")
    }

    return {
        "per_class": per_class,
        "accuracy": _safe_div(float(np.sum(y_true == y_pred)), n),
        "macro_avg": {**macro, "support": n},
        "weighted_avg": {**weighted, "support": n},
        "auroc": roc_auc_score(y_true, y_prob),
        "threshold": float(threshold),
        "support": n,
    }


def flatten_report(report: Dict[str, object]) -> Dict[str, float]:
    """Flatten nested report keys for CSV/JSON reporting."""

    out = {
        "accuracy": float(report["accuracy"]),
        "auroc": float(report["auroc"]),
        "threshold": float(report["threshold"]),
        "support": float(report["support"]),
    }
    for key in ("macro_avg", "weighted_avg"):
        for metric, value in report[key].items():  # type: ignore[index]
            out[f"{key}_{metric}"] = float(value)
    for label, stats in report["per_class"].items():  # type: ignore[union-attr]
        for metric, value in stats.items():
            out[f"class_{label}_{metric}"] = float(value)
    return out

"""Threshold selection and fraud-class evaluation."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

REVIEW_BUDGET = 0.005


def choose_threshold(y, scores, budget=REVIEW_BUDGET):
    """Maximize F2 within a human-review budget. Ties favor fewer reviews."""
    order = np.argsort(-scores, kind="stable")
    s = np.asarray(scores)[order]
    positives = np.asarray(y)[order]
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    allowed = ends[ends + 1 <= int(len(s) * budget)]
    if not len(allowed):
        return float(np.nextafter(s[0], np.inf))
    tp = positives.cumsum()[allowed]
    f2 = 5 * tp / (4 * positives.sum() + allowed + 1)
    return float(s[allowed[np.argmax(f2)]])


def metrics(y, scores, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel())
    return dict(ap=float(average_precision_score(y, scores)), threshold=threshold,
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                f2=5 * tp / max(1, 5 * tp + 4 * fn + fp), review_rate=(tp + fp) / len(y),
                tn=tn, fp=fp, fn=fn, tp=tp)


def pr_points(y, scores):
    """Precision at the best attainable threshold for each recall floor (PR envelope)."""
    p, r, _ = precision_recall_curve(y, scores)
    return [[float(floor), float(p[r >= floor].max())] for floor in np.linspace(0, 1, 201)]

"""Scores used everywhere: PR-AUC, plus fraud caught inside the alert budget (riskiest 1%)."""
import numpy as np
from sklearn.metrics import average_precision_score

from frl.config import TOP_FRAC


def top_mask(scores, frac=TOP_FRAC):
    """Flag the riskiest `frac` of payments (stable order, so ties break the same way every run)."""
    k = int(np.ceil(frac * len(scores)))
    mask = np.zeros(len(scores), bool)
    mask[np.argsort(-np.asarray(scores), kind="stable")[:k]] = True
    return mask


def evaluate(y, scores, amount, frac=TOP_FRAC):
    y, amount = np.asarray(y), np.asarray(amount, float)
    flag, fraud_usd = top_mask(scores, frac), amount * y
    return {"pr_auc": average_precision_score(y, scores),
            "recall_top1": y[flag].sum() / y.sum(),
            "recall_ceiling": min(flag.sum(), y.sum()) / y.sum(),  # best possible: budget / number of frauds
            "value_top1": fraud_usd[flag].sum() / fraud_usd.sum(),
            "value_top1_usd": fraud_usd[flag].sum()}

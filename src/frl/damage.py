"""Simulated label problems. Each returns (labels the model trains on, rows it can train on).
Only training labels are damaged; the test period always keeps its true labels."""
import numpy as np

from frl.metrics import top_mask

DAY = 86_400


def late(train, days):
    """Chargebacks take time: fraud in the newest `days` of training has not been reported yet,
    so it still looks genuine."""
    y = train.isFraud.copy()
    y[train.TransactionDT > train.TransactionDT.max() - days * DAY] = 0
    return y, np.ones(len(train), bool)


def missing(train, frac, seed):
    """Some fraud is never reported (e.g. the customer never notices): a random share of fraud
    labels flips to genuine."""
    y = train.isFraud.copy()
    fraud = np.flatnonzero(y.to_numpy())
    flip = np.random.default_rng(seed).choice(fraud, round(frac * len(fraud)), replace=False)
    y.iloc[flip] = 0
    return y, np.ones(len(train), bool)


def blocked_mask(train, first_scores, frac):
    """The old model (trained on period 1) blocks its riskiest `frac` of payments in each later
    period. Blocked payments never complete, so their true outcome is never seen."""
    blocked = np.zeros(len(train), bool)
    period = train.period.to_numpy()
    for p in np.unique(period[period > 1]):
        idx = np.flatnonzero(period == p)
        blocked[idx[top_mask(first_scores[idx], frac)]] = True
    return blocked


def blocked(train, first_scores, frac):
    """Blocked payments have no label, so they drop out of training."""
    return train.isFraud.copy(), ~blocked_mask(train, first_scores, frac)

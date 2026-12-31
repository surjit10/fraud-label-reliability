"""Step 6: one fix per label problem. Each returns (labels, rows to train on, sample weights or None)."""
import numpy as np
from sklearn.utils.class_weight import compute_sample_weight

from frl import damage
from frl.config import RELEASE_RATE


def drop_recent(train, days):
    """Late labels: recent fraud is not reported yet, so do not trust recent rows at all.
    Drop the newest `days` of training (fraud and genuine alike) and learn from older, settled data."""
    y, _ = damage.late(train, days)
    keep = (train.TransactionDT <= train.TransactionDT.max() - days * damage.DAY).to_numpy()
    return y, keep, None


def reweight(y):
    """Missing labels: give each class equal total weight, so the fewer remaining fraud labels count more."""
    return compute_sample_weight("balanced", y)


def release(train, first_scores, frac, seed, rate=RELEASE_RATE):
    """Blocked payments: let a random `rate` of would-be-blocked payments through, so their true
    outcome is seen, and weight each by 1/rate so they stand in for all the blocked payments like them."""
    blocked = damage.blocked_mask(train, first_scores, frac)
    released = blocked & (np.random.default_rng(seed).random(len(train)) < rate)
    return train.isFraud.copy(), ~blocked | released, np.where(released, 1 / rate, 1.0)

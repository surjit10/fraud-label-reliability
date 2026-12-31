"""Step 5: each label problem damages exactly what it should, and nothing else."""
import numpy as np
import pandas as pd

from frl import damage

DAY = damage.DAY


def toy_train(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"TransactionDT": np.sort(rng.integers(0, 120 * DAY, n)),
                         "isFraud": (rng.random(n) < 0.1).astype(int),
                         "period": np.repeat([1, 2, 3, 4], n // 4)})


def test_late_hides_only_recent_fraud():
    t = toy_train()
    y, keep = damage.late(t, 30)
    recent = t.TransactionDT > t.TransactionDT.max() - 30 * DAY
    assert keep.all()
    assert (y[recent] == 0).all()                           # recent fraud looks genuine
    assert (y[~recent] == t.isFraud[~recent]).all()         # older labels untouched


def test_missing_flips_exact_share_of_fraud_and_is_seeded():
    t = toy_train()
    y, keep = damage.missing(t, 0.30, seed=1)
    flipped = (t.isFraud == 1) & (y == 0)
    assert keep.all() and flipped.sum() == round(0.30 * t.isFraud.sum())
    assert ((t.isFraud == 0) <= (y == 0)).all()             # genuine labels never change
    assert y.equals(damage.missing(t, 0.30, seed=1)[0])     # same seed, same damage
    assert not y.equals(damage.missing(t, 0.30, seed=2)[0])


def test_blocked_removes_top_share_of_each_later_period_only():
    t = toy_train()
    scores = np.random.default_rng(3).random(len(t))
    y, keep = damage.blocked(t, scores, 0.02)
    assert y.equals(t.isFraud)                              # labels unchanged, rows removed instead
    assert keep[t.period == 1].all()                        # period 1 trained the blocker
    for p in (2, 3, 4):
        idx = np.flatnonzero(t.period == p)
        removed = idx[~keep[idx]]
        assert len(removed) == int(np.ceil(0.02 * len(idx)))
        assert scores[removed].min() >= scores[idx[keep[idx]]].max()   # the riskiest ones


def test_fixes_do_what_they_say():
    from frl import fixes
    t = toy_train()
    y, keep, w = fixes.drop_recent(t, 30)
    assert w is None and not keep[(t.TransactionDT > t.TransactionDT.max() - 30 * DAY).to_numpy()].any()
    assert (y[keep] == t.isFraud[keep]).all()               # what is left has settled, true labels

    y_missing, _ = damage.missing(t, 0.3, seed=0)
    w = fixes.reweight(y_missing)
    assert np.isclose(w[y_missing == 1].sum(), w[y_missing == 0].sum())   # classes weigh the same

    scores = np.random.default_rng(3).random(len(t))
    y, keep, w = fixes.release(t, scores, 0.02, seed=0, rate=0.5)
    blocked = damage.blocked_mask(t, scores, 0.02)
    released = blocked & keep
    assert 0 < released.sum() < blocked.sum()              # some, not all, blocked payments let through
    assert (w[released] == 2).all() and (w[~blocked] == 1).all()          # weight 1/rate on released only

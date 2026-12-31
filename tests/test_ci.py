"""Step 7: the fast bootstrap scoring equals scikit-learn on the expanded resample."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from frl.ci import bootstrap, interval, weighted_metrics
from frl.metrics import evaluate


def toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(float)
    scores = np.round(rng.random(n) + y * 0.5, 2)          # rounding creates many tied scores
    return scores, y, rng.gamma(2, 50, n)


def test_weight_one_matches_sklearn_and_evaluate():
    s, y, amt = toy()
    r = weighted_metrics(s, y, amt, np.ones((1, len(s))))
    ref = evaluate(y.astype(int), s, amt)
    assert r["pr_auc"][0] == pytest.approx(average_precision_score(y, s), abs=1e-9)
    assert r["value_top1"][0] == pytest.approx(ref["value_top1"], abs=1e-9)


def test_counts_match_an_expanded_resample():
    s, y, amt = toy(seed=1)
    w = np.random.default_rng(2).multinomial(len(s), np.full(len(s), 1 / len(s)), size=3).astype(np.float32)
    r = weighted_metrics(s, y, amt, w)
    for i in range(3):
        idx = np.repeat(np.arange(len(s)), w[i].astype(int))         # the resample written out row by row
        assert r["pr_auc"][i] == pytest.approx(average_precision_score(y[idx], s[idx]), abs=1e-9)
        assert r["value_top1"][i] == pytest.approx(evaluate(y[idx].astype(int), s[idx], amt[idx])["value_top1"], abs=1e-9)


def test_paired_bootstrap_of_identical_models_is_exactly_zero():
    s, y, amt = toy(seed=3)
    preds = pd.DataFrame({"isFraud": y, "TransactionAmt": amt, "a": s, "b": s})
    boot = bootstrap(preds, ["a", "b"], b=50)
    ci = interval(boot["a"]["pr_auc"] - boot["b"]["pr_auc"])
    assert ci["delta"] == ci["ci_low"] == ci["ci_high"] == 0 and not ci["clear"]

"""Step 4: the alert-budget metrics are computed correctly, and the time split never mixes periods."""
import numpy as np
import pandas as pd
import pytest

from frl.config import DB_PATH, TEST_PERIOD, TRAIN_PERIODS, VAL_PERIOD
from frl.data import inputs, split
from frl.metrics import evaluate, top_mask


def test_top_mask_flags_exactly_the_budget():
    scores = np.linspace(0, 1, 250)
    m = top_mask(scores, 0.01)
    assert m.sum() == 3 and m[-3:].all()          # ceil(1% of 250) = 3, the three highest scores


def test_evaluate_by_hand():
    # 200 payments, budget 1% = 2 flagged (the two highest scores: rows 0 and 1).
    y = np.zeros(200, int); y[[0, 2, 3]] = 1
    amount = np.ones(200); amount[[0, 2, 3]] = [100.0, 50.0, 50.0]
    scores = np.zeros(200); scores[[0, 1]] = [0.9, 0.8]
    r = evaluate(y, scores, amount, 0.01)
    assert r["recall_top1"] == pytest.approx(1 / 3)        # 1 of 3 frauds caught
    assert r["value_top1"] == pytest.approx(100 / 200)     # $100 of $200 fraud caught
    assert r["value_top1_usd"] == 100
    assert r["recall_ceiling"] == pytest.approx(2 / 3)     # only 2 alerts for 3 frauds


def test_split_and_inputs_on_toy_frame():
    df = pd.DataFrame({"TransactionID": range(6), "TransactionDT": range(6), "isFraud": 0, "period": [1, 2, 3, 4, 5, 6],
                       "TransactionAmt": 1.0, "ProductCD": list("WWCCHH")})
    train, val, test = split(df)
    assert train.period.tolist() == [1, 2, 3, 4] and val.period.tolist() == [5] and test.period.tolist() == [6]
    assert inputs(df) == (["ProductCD"], ["TransactionAmt"])   # ID, time, label and period are never inputs


@pytest.mark.skipif(not DB_PATH.exists(), reason="real data not loaded")
def test_real_periods_are_ordered_in_time():
    from frl.data import load
    train, val, test = split(load(frac=0.05))
    assert set(train.period) == set(TRAIN_PERIODS) and set(val.period) == {VAL_PERIOD} and set(test.period) == {TEST_PERIOD}
    assert train.TransactionDT.max() < val.TransactionDT.min() and val.TransactionDT.max() < test.TransactionDT.min()

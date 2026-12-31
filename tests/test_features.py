"""Step 3: card-history features use only strictly earlier payments and never the fraud label."""
import re

import numpy as np
import pandas as pd
import pytest

from frl.config import DB_PATH
from frl.db import connect, read_sql
from frl.features import build

COLS = ["past_txn_count", "secs_since_last_txn", "amt_to_past_avg"]


def features_for(df):
    """Run the real feature SQL on a small DataFrame posing as the `txn` table."""
    with connect(":memory:") as con:
        con.register("src", df)
        con.execute("CREATE TABLE txn AS SELECT * FROM src")
        build(con)
        return con.execute("SELECT * FROM features ORDER BY TransactionID").df().set_index("TransactionID")


def payments(dt, amt, card1, fraud=0, card2=100.0):
    n = len(dt)
    return pd.DataFrame({"TransactionID": np.arange(1, n + 1), "TransactionDT": dt, "TransactionAmt": amt,
                         "isFraud": fraud, "card1": card1, "card2": card2, "card3": 150.0, "card5": 226.0, "addr1": 315.0})


def random_payments(seed=0, n=400):
    rng = np.random.default_rng(seed)
    # Few cards and a narrow time range, so same-second ties are common.
    return payments(np.sort(rng.integers(0, 1_500, n)), rng.gamma(2, 50, n).round(2),
                    rng.choice([1, 2, 3, 4], n), (rng.random(n) < 0.1).astype(int),
                    np.where(rng.random(n) < 0.2, np.nan, 100.0))


def test_known_answers_and_same_second_ties():
    df = payments([100, 100, 200, 500, 150], [10.0, 30.0, 20.0, 40.0, 5.0], [7, 7, 7, 7, 8])
    f = features_for(df)
    # Rows 1 and 2 share a second, so neither sees the other: both are "first" payments.
    assert f.past_txn_count.tolist() == [0, 0, 2, 3, 0]
    assert f.secs_since_last_txn.tolist()[2:4] == [100, 300]
    assert f.amt_to_past_avg.tolist()[2:4] == pytest.approx([20 / 20, 40 / 20])
    assert f.loc[[1, 2, 5], ["secs_since_last_txn", "amt_to_past_avg"]].isna().all().all()


def test_missing_card_part_is_its_own_card():
    f = features_for(payments([10, 20], [5.0, 5.0], [7, 7], card2=[100.0, np.nan]))
    assert f.card_id.tolist() == ["7|100|150|226|315", "7|NA|150|226|315"]
    assert f.past_txn_count.tolist() == [0, 0]


def test_changing_the_future_does_not_change_the_past():
    df = random_payments()
    cutoff = df.TransactionDT.median()
    future = df.TransactionDT > cutoff
    rng = np.random.default_rng(1)
    changed = df.copy()
    changed.loc[future, "TransactionAmt"] *= rng.uniform(0.1, 10, future.sum())
    changed.loc[future, "isFraud"] = 1 - changed.loc[future, "isFraud"]
    changed = changed.drop(changed[future].sample(frac=0.5, random_state=0).index)  # and delete half of it

    past_ids = df.TransactionID[~future]
    pd.testing.assert_frame_equal(features_for(df).loc[past_ids], features_for(changed).loc[past_ids])


def test_fraud_labels_are_never_used():
    df = random_payments(seed=2)
    pd.testing.assert_frame_equal(features_for(df), features_for(df.assign(isFraud=1 - df.isFraud)))
    sql_without_comments = re.sub(r"--.*", "", read_sql("03_features.sql"))
    assert "isfraud" not in sql_without_comments.lower()


@pytest.mark.skipif(not DB_PATH.exists(), reason="real data not loaded (run make data features)")
def test_real_data_cut_at_day_90_gives_identical_features():
    """Rebuild features from only the first 90 days; those rows must match the full-data features."""
    with connect(":memory:") as con:
        con.execute(f"ATTACH '{DB_PATH}' AS src (READ_ONLY)")
        if not con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE database_name = 'src' AND table_name = 'features'").fetchone()[0]:
            pytest.skip("features table not built (run make features)")
        con.execute("""CREATE TABLE txn AS
                       SELECT TransactionID, TransactionDT, TransactionAmt, card1, card2, card3, card5, addr1
                       FROM src.txn WHERE TransactionDT < (SELECT MIN(TransactionDT) + 90 * 86400 FROM src.txn)""")
        build(con)
        cut = con.execute("SELECT * FROM features ORDER BY TransactionID").df()
        full = con.execute("SELECT f.* FROM src.features f SEMI JOIN txn USING (TransactionID) ORDER BY TransactionID").df()
    assert len(cut) > 250_000
    pd.testing.assert_frame_equal(cut, full, rtol=1e-9)

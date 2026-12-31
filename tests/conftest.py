"""Shared fixture: a tiny made-up dataset in the Kaggle layout, loaded into a throw-away DuckDB."""
import numpy as np
import pandas as pd
import pytest

from frl import load


@pytest.fixture(scope="session")
def tiny_db(tmp_path_factory):
    d, rng, n = tmp_path_factory.mktemp("data"), np.random.default_rng(0), 400
    t = pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "isFraud": (rng.random(n) < 0.05).astype(int),
        "TransactionDT": np.sort(rng.integers(86_400, 86_400 * 60, n)),
        "TransactionAmt": rng.gamma(2, 80, n).round(2),
        "card4": rng.choice(["visa", "mastercard", None], n),
        "card6": rng.choice(["debit", "credit"], n),
        "C1": rng.integers(0, 5, n).astype(float),
    })
    t.to_csv(d / "train_transaction.csv", index=False)
    ident = t.sample(100, random_state=0)[["TransactionID"]].assign(id_01=-5.0, DeviceType=rng.choice(["mobile", "desktop", None], 100))
    ident.to_csv(d / "train_identity.csv", index=False)
    load.main(d, d / "tiny.duckdb")
    return d / "tiny.duckdb"

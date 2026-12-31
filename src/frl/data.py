"""Model table: load it, split it by time period, and list the input columns."""
import numpy as np
from pandas.api.types import is_numeric_dtype

from frl.config import N_PERIODS, SEED, TEST_PERIOD, TRAIN_PERIODS, VAL_PERIOD
from frl.db import connect, read_sql

NOT_INPUTS = {"TransactionID", "TransactionDT", "isFraud", "period"}


def load(frac=None, seed=SEED):
    """All payments (or a seeded random share of them); numbers as float32 to halve memory."""
    with connect(read_only=True) as con:
        df = con.execute(read_sql("04_model_table.sql", n_periods=N_PERIODS)).df()
    if frac:
        df = df.sample(frac=frac, random_state=seed).sort_values(["TransactionDT", "TransactionID"])
    num = [c for c in inputs(df)[1] if df[c].dtype != np.float32]
    df[num] = df[num].astype(np.float32)
    return df.reset_index(drop=True)


def inputs(df):
    """(categorical, numeric) input columns. Text columns are categorical, everything else numeric."""
    cols = [c for c in df.columns if c not in NOT_INPUTS]
    cat = [c for c in cols if not is_numeric_dtype(df[c])]
    return cat, [c for c in cols if c not in cat]


def split(df):
    """Train on periods 1-4, choose settings on 5, report on 6."""
    p = df.period
    return df[p.isin(TRAIN_PERIODS)], df[p == VAL_PERIOD], df[p == TEST_PERIOD]

"""Shared paths and constants, so every step reads the same settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQL, RESULTS, NOTEBOOKS = ROOT / "sql", ROOT / "results", ROOT / "notebooks"
FIGURES = RESULTS / "figures"
# Overrides: FRL_DATA = folder with the CSVs (e.g. Kaggle's read-only input folder),
# FRL_DB = where the DuckDB file goes (a writable place; tests use a throw-away one).
DATA = Path(os.environ.get("FRL_DATA", ROOT / "data"))
DB_PATH = Path(os.environ.get("FRL_DB", ROOT / "data" / "fraud.duckdb"))

SEED = 42                  # default seed for anything random
SEEDS = (0, 1, 2, 3, 4)    # repeats for random label damage and fixes

# Time split: six equal-width periods of TransactionDT.
N_PERIODS, TRAIN_PERIODS, VAL_PERIOD, TEST_PERIOD = 6, (1, 2, 3, 4), 5, 6
TOP_FRAC = 0.01            # alert budget: the riskiest 1% of payments get reviewed

# Step 5 label damage (training labels only; the test labels are never touched).
LATE_DAYS = (15, 30, 60)          # fraud in the newest N days of training not reported yet
MISSING_FRACS = (0.05, 0.15, 0.30)  # share of training fraud never reported
BLOCK_FRACS = (0.01, 0.02)        # riskiest share of payments blocked by the old model
RELEASE_RATE = 0.05               # Step 6: share of would-be-blocked payments let through to learn from

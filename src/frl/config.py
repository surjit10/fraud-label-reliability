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

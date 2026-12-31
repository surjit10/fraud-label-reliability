"""Shared paths and constants, so every step reads the same settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, SQL, RESULTS, NOTEBOOKS = ROOT / "data", ROOT / "sql", ROOT / "results", ROOT / "notebooks"
FIGURES = RESULTS / "figures"
DB_PATH = DATA / "fraud.duckdb"

SEED = 42                  # default seed for anything random
SEEDS = (0, 1, 2, 3, 4)    # repeats for random label damage and fixes

# fraud-label-reliability

**Question:** How much do late, missing or blocked fraud labels hurt a fraud model, and which fix recovers the most money?

> Work in progress. Method, results and charts are added step by step (see [tracker/PROJECT_TRACKER.md](tracker/PROJECT_TRACKER.md)).

## Data
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection). Put `train_transaction.csv` and `train_identity.csv` in `data/`. Data is never committed. Kaggle's test files are not used because they have no fraud labels.

## Setup
```bash
make setup          # creates .venv, installs pinned requirements and the frl package
make test
```

## Layout
| Folder | Contents |
|---|---|
| `sql/` | DuckDB SQL: loading, data-quality checks, features |
| `src/frl/` | Python package: data, models, metrics, experiments |
| `notebooks/` | Notebooks that tell the story of each step |
| `tests/` | Leakage and unit tests |
| `results/` | Every number and chart used in the reports |
| `reports/` | One-page report for a risk manager |
| `tracker/` | Project plan, status and decision log |

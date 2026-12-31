# CLAUDE.md: fraud-label-reliability

**Read [tracker/PROJECT_TRACKER.md](tracker/PROJECT_TRACKER.md) before every step.** It holds the blueprint, the status of each step and the decision log.

## Question
How much do late, missing or blocked fraud labels hurt a fraud model, and which fix recovers the most money?

## Data
IEEE-CIS Fraud Detection (https://www.kaggle.com/c/ieee-fraud-detection).
`data/train_transaction.csv` and `data/train_identity.csv` only. Never use Kaggle's test files: they have no fraud labels.

## Tools
Python, SQL, DuckDB, pandas, NumPy, scikit-learn, Jupyter, matplotlib. Use the project venv: `.venv/bin/python`.

## Rules for every step
- Do one step at a time, then stop and wait for the user's review.
- Explain each decision in simple words so the user can defend it in an interview.
- Keep SQL in `sql/`, notebooks in `notebooks/` and outputs in `results/`.
- Use fixed random seeds. Never invent or hand-type results.
- Never commit `data/` or secrets to git.
- Commit locally after each step the user approves. Push only in step 10, or when the user explicitly asks.
- **Single contributor: surjit10.** Commits use the repo's git identity. Never add `Co-Authored-By` or any other attribution trailer to commits or PRs.

## Before starting each step
1. Read this file and the tracker, then run `git log --oneline` and `git status`.
2. Read the code in `src/frl/`, `sql/`, `tests/` and the files in `results/` from earlier steps.
3. Run `make test` so you start from a passing state.
4. Reuse existing helpers and constants (`frl.config`). Do not duplicate logic.
5. Only then plan and write the new step.

## Code style
- Short, vectorised and readable: fewer lines, no dead code, no copy-paste between modules.
- Comments are natural sentences that explain *why*, not *what*.
- Non-trivial SQL lives in `sql/*.sql`. Python only loads and runs it.
- Each step has one entry point (`python -m frl.<module>`) and a `make` target.
- Numbers in reports come only from files in `results/`.

# Project tracker: fraud-label-reliability

This file is the single source of truth for **how to proceed**. Read it at the start of every step, and update it at the end of every step.

---

## 1. Rules (set by the project owner)

1. Do one step at a time, then stop and wait for review.
2. Explain each decision in simple words, so it can be defended in an interview.
3. SQL in `sql/`, notebooks in `notebooks/`, outputs in `results/`.
4. Fixed random seeds. Never invent or hand-type results.
5. Never commit `data/` or secrets to git.
6. Commit locally after each approved step. Push only in step 10, or when the owner explicitly asks.
   *Log: on 2026-12-31 the owner asked for Step 1 to be pushed straight away, and then Steps 2–4, so Step 4 can be trained on Kaggle.*
7. **Only one contributor: surjit10.** No `Co-Authored-By` or other attribution trailers in commits or PRs.
8. Use the project venv (`.venv/`). Keep code optimised and short, with natural comments, in a professional layout.
9. Before coding a step, first understand the current state (code, results, tracker), so every step stays consistent with the ones before it.

### Your own rules (add below)
- **All training runs on Kaggle, never on the laptop** (2026-12-31). Runs go as private Kaggle kernels under the owner's account. Only seconds-long work runs locally: pytest, git, merging results, and (owner's OK, 2026-12-31) the Step 7 bootstrap (about 30 s) and charts.
- Goal: finish the whole project today (2026-12-31). Keep each step moving.
- **Auto-advance** (2026-12-31): if a step's results look correct (no leakage, numbers make sense, tests pass), commit and push it as surjit10 and start the next step without waiting. Stop and ask only if something looks wrong.

---

## 2. Workflow for every step

```
read CLAUDE.md + this tracker → git log/status → read src/, sql/, tests/, results/
→ make test (must pass) → plan the step (reuse existing helpers)
→ write code → run it → check outputs and sanity-check the numbers
→ summarise for review (what, why, simple explanations, numbers from results/)
→ update this tracker (status, decisions, change log) → STOP and wait
→ after approval: git commit (author surjit10, no trailers)
```

**Definition of done for a step:** code runs from a clean state with one `make` target, tests pass, outputs are in `results/`, the tracker is updated and the owner has approved.

---

## 3. Status

| Step | Name | Status | Main outputs |
|---|---|---|---|
| 1 | Setup | ✅ approved, committed, pushed | folders, venv, `requirements.txt`, `.gitignore`, `CLAUDE.md`, this tracker |
| 2 | SQL and data quality | ✅ approved, committed (local) | `sql/01_load.sql`, `sql/02_quality_checks.sql`, `notebooks/01_data_quality.ipynb` |
| 3 | Features | ✅ approved, committed (local) | `sql/03_features.sql`, `sql/03_feature_summary.sql`, `tests/test_features.py`, `results/feature_summary.csv` |
| 4 | Baseline | ✅ done (auto-advance), committed and pushed | `results/baseline.csv`, `results/baseline_grid.csv`, `results/best_model.json`, `results/leakage_check.csv` |
| 5 | Damage the labels | ✅ done (auto-advance), committed and pushed | `results/label_damage.csv`, `results/label_damage_sample10.csv` |
| 6 | Test fixes | ✅ done (auto-advance), committed and pushed | `results/fixes.csv` |
| 7 | Confidence intervals and charts | ✅ done (auto-advance), committed and pushed | `results/bootstrap_ci.csv`, `results/figures/*.png` |
| 8 | Report and README | ✅ done (auto-advance), committed and pushed | `reports/risk_report.md`, `README.md`, `results/key_numbers.json` |
| 9 | Final check | ✅ rerun verified, committed and pushed (interview practice ongoing) | identical rerun, numbers check |
| 10 | Publish | ✅ published | https://github.com/surjit10/fraud-label-reliability |

Legend: ⬜ not started · 🔵 in progress · 🟡 waiting for review · ✅ approved and committed

---

## 4. Target folder layout

```
fraud-label-reliability/
├── CLAUDE.md                 # rules for the AI assistant
├── README.md                 # question, method, results, how to run
├── Makefile                  # one target per step: make data / features / baseline / ...
├── pyproject.toml            # makes src/frl importable, pytest config
├── requirements.txt          # pinned versions
├── data/                     # raw CSVs + fraud.duckdb (git-ignored)
├── sql/                      # 01_load, 02_quality_checks, 03_features, 04_model_table
├── src/frl/                  # the Python package
│   ├── config.py             # paths, seeds, constants
│   ├── db.py                 # DuckDB connection, run .sql files, named queries
│   ├── data.py               # model table, time periods, sampling
│   ├── models.py             # logistic regression and HistGradientBoosting pipelines
│   ├── metrics.py            # PR-AUC, recall and value caught in top 1%, bootstrap
│   ├── damage.py             # late / missing / blocked label damage
│   ├── fixes.py              # the three fixes
│   └── <step modules>        # baseline.py, label_damage.py, run_fixes.py, ci.py, plots.py
├── notebooks/                # 01_data_quality ... one per step that needs a story
├── tests/                    # leakage and unit tests
├── results/                  # CSV/JSON outputs + figures/ (committed)
├── reports/                  # one-page risk-manager report
└── tracker/PROJECT_TRACKER.md
```

Modules are created only when their step needs them, so there is no empty code.

---

## 5. Blueprint, step by step

### Step 1: Setup ✅
- Folder layout as above. `.gitkeep` keeps the empty folders in git.
- `.venv` with pinned `requirements.txt`, and `pip install -e .` so notebooks and tests can `import frl`.
- `.gitignore` blocks `data/`, `*.duckdb`, `.venv`, secrets (`.env`, `kaggle.json`, keys) and per-row prediction files.
- Git repo on branch `main`, remote `origin = github.com/surjit10/fraud-label-reliability`.

### Step 2: SQL and data quality
**Done:** `db.py`, `load.py`, `plots.py`, `sql/01_load.sql`, `sql/02_quality_checks.sql`, the executed notebook with its summary, and `tests/test_data_quality.py`. `make data` takes about 35 s and `make quality` about 7 s.
**Findings that shape later steps** (from the notebook): fraud rate drifts by week (2.07%–5.07%), so the time split is essential. 76% of payments have no identity row, and that group's fraud rate is much lower. Heavy missingness favours HistGradientBoosting, and logistic regression needs imputation plus missing indicators. 72.8% of fraud dollars are in the 100–1,000 bands, so value caught matters.

**Build**
- `src/frl/db.py`: `connect()` opens `data/fraud.duckdb`, `run_sql(file, **params)` runs a script, and `queries(file)` reads named blocks (`-- name: row_counts`) into a dict. The notebook then just loops over the checks.
- `sql/01_load.sql`: `read_csv_auto` both CSVs into `transactions` and `identity`, then `txn = transactions LEFT JOIN identity USING (TransactionID)`.
- `sql/02_quality_checks.sql`, named queries:
  - `row_counts`: rows in transactions, identity and txn (the join must keep every transaction row).
  - `duplicates`: duplicated `TransactionID` in each table.
  - `missing_values`: share of nulls per column, using DuckDB `UNPIVOT` / `SUMMARIZE`, top 30 shown.
  - `fraud_by_week`: `TransactionDT // 604800` → week, rows, fraud rate.
  - `fraud_by_amount_band`: fixed bands 0–25, 25–50, 50–100, 100–250, 250–500, 500–1000, 1000+.
  - `fraud_by_card_type`: `card4` (network) × `card6` (debit/credit).
  - `fraud_by_device`: `DeviceType`, with missing identity shown as its own `no identity` group.
- `notebooks/01_data_quality.ipynb`: runs every check, shows tables and one weekly fraud-rate chart, and ends with a short summary written from the outputs.
- `make data` builds the DB, and `make quality` executes the notebook.

**Interview points:** why a LEFT JOIN (identity exists for only some payments, and we must not drop payments), and why fraud rate by week matters (it shows drift before we choose a time split).

### Step 3: Features (no future data)
**Done:** `make features` builds the `features` table in under 1 s and writes `results/feature_summary.csv`. All 5 feature tests pass. Three planted leaks were each caught by the tests: a `ROWS` frame, a frame that includes the future, and use of the label.
**Limitation found:** left-censoring. The data starts on day 1, so a card's history before then is unknown, and early payments look like "first" payments more often. All models see the same features, so comparisons between label problems stay fair.

**Build** `sql/03_features.sql` → table `features(TransactionID, card_id, past_txn_count, secs_since_last_txn, amt_to_past_avg)`.
- `card_id = card1|card2|card3|card5|addr1`, with NULLs written as `NA` so they do not merge silently.
  **Limitation:** this is an approximate card ID. Two real cards can share it, and one card that changes address splits into two IDs.
- Window `PARTITION BY card_id ORDER BY TransactionDT RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`.
  `RANGE … 1 PRECEDING` on the integer seconds means *strictly earlier*: payments in the same second are **not** counted, whatever their row order.
  - `past_txn_count = COUNT(*) OVER w`
  - `secs_since_last_txn = TransactionDT - MAX(TransactionDT) OVER w` (NULL for a first payment)
  - `amt_to_past_avg = TransactionAmt / AVG(TransactionAmt) OVER w`
- `isFraud` is never read in this SQL.

**Tests** (`tests/test_features.py`)
1. A tiny hand-made table with known answers, including two payments in the same second.
2. Future-invariance test: change or delete every row after time T (amounts *and* fraud labels), recompute, and check that features for rows ≤ T are identical.
3. Static check: the feature SQL text never mentions `isFraud`.
4. On real data (skipped if the DB is missing): features computed on data cut at day 90 equal the full-data features for those rows.

**Interview point:** "strictly earlier" plus "no labels" is exactly what a live system can know at decision time.

### Step 4: Baseline
**Result** (from `results/baseline.csv`, trained on Kaggle, 31 min of fitting for 18 settings):
- Chosen on validation: **HistGradientBoosting** (learning_rate 0.1, 127 leaves, 1000 trees), validation PR-AUC 0.605.
- Test (period 6): PR-AUC **0.510**, recall in top 1% 0.246 (ceiling 0.286), fraud value caught in top 1% **14.8% ($68,804)**.
- Logistic regression test: PR-AUC 0.282, value caught 6.8%.
- Leakage check: the best single feature (C12) reaches PR-AUC 0.195 alone, so there is no leak. Train PR-AUC = 1.0 is memorisation by a 1000-tree model; validation and test are normal.
- Validation → test drop (0.605 → 0.510): period 6 is further from training (drift).
- The best setting sits at the edge of the grid (largest model). More trees might add a little, but that does not change a study of *relative* damage.
- Kaggle rebuilt `feature_summary.csv` identical to the local one, so features are reproducible.

**Build**
- `sql/04_model_table.sql`: `txn JOIN features`, plus `period = 1..6` from six **equal-width** bins of `TransactionDT` (min to max). Periods 1–4 train, 5 validation, 6 test.
- `src/frl/data.py`: loads the model table as float32, gives the feature list and `split(df) → train/val/test`, and `sample(df, frac, seed)` for the 10% dry runs.
- Feature set: `TransactionAmt`, `ProductCD`, `card1–6`, `addr1–2`, `dist1–2`, email domains, `C1–C14`, `D1–D15`, `M1–M9`, identity `id_01–id_38`, `DeviceType`, `DeviceInfo` and the 3 engineered features.
  Excluded: `TransactionID`, `TransactionDT` (time index), `isFraud`, and `V1–V339` (339 anonymous, highly redundant columns; they add memory and add nothing explainable). This is noted as a limitation and may be tried as a validation-only ablation.
- `src/frl/models.py`:
  - Logistic regression: median impute + missing indicator → StandardScaler, plus OneHotEncoder(min_frequency) for categoricals.
  - HistGradientBoostingClassifier: OrdinalEncoder for categoricals (rare levels grouped), native NaN handling, `early_stopping=False` because its built-in random holdout would break the time split.
- `src/frl/metrics.py`
  - `pr_auc` = average precision. It suits ~3.5% fraud, where ROC-AUC looks good too easily.
  - `top_mask(scores, 0.01)` flags the riskiest 1% of payments (the alert budget).
  - `recall_top1` = fraud caught in the top 1% / all fraud.
  - `value_top1` = fraud $ caught in the top 1% / all fraud $, plus the $ amount itself.
- `src/frl/baseline.py`: a small grid for each model, scored on **validation only** (PR-AUC). The best settings are refit on periods 1–4 and scored on test. Outputs: `results/baseline.csv` (model, params, split, metrics) and `results/best_model.json`.
- Leakage check if scores look too good (for example test PR-AUC far above what is usual for this dataset): single-feature PR-AUC, permutation importance on validation, and confirm no ID or time columns.

**Interview points:** why a time split rather than a random one (a random split leaks the future and overstates the score), and why a top-1% budget (an investigation team can review only so many alerts).

### Step 5: Damage the labels (training labels only)
**Result** (`results/label_damage.csv`; 21 full-data runs plus a 10% sample run, 5 parallel Kaggle jobs, about 25 min of wall time). Test PR-AUC (clean 0.510) and change in fraud value caught in the top 1% (clean 14.8%):
- **Late:** 15 days 0.384 (−2.1 pp value), 30 days 0.365 (−2.9 pp), 60 days 0.271 (−4.0 pp). By far the most damaging, and it gets worse with delay.
- **Missing (mean of 5 seeds):** 5% 0.496, 15% 0.481, 30% 0.460. PR-AUC drops steadily, but value caught is *higher* than clean (+0.8 to +1.3 pp).
- **Blocked:** top 1% 0.497, top 2% 0.493. Small PR-AUC loss, value caught higher (+1.8 to +2.2 pp).
- Why late hurts most: it hides fraud in the newest training data, the part closest to the test period, so recent fraud patterns are taught as "genuine". Missing labels are random, so the remaining fraud still shows what fraud looks like.
- The dollar metric (about 874 alerts in the test month) is noisy. Step 7's intervals decide which differences are real.
- Checks: labels hidden = exactly 5/15/30% of 14,748 training frauds. Blocked rows = exactly 1%/2% of periods 2–4. The clean run reproduces Step 4 to the cent. The 10% sample ranks the problems the same way.
**Build** `src/frl/damage.py` (pure functions that return a new `y` or a keep-mask) and `src/frl/label_damage.py` (the runner).
- The model is always the best baseline config, and it is always scored on the **original** test labels.
- **A. Late:** fraud with `TransactionDT` in the last 15 / 30 / 60 days of training → relabelled genuine (chargebacks not arrived yet). Deterministic.
- **B. Missing:** a random 5 / 15 / 30% of training fraud → genuine. Seeds 0–4.
- **C. Blocked:** first model = best config trained on period 1. Score periods 2–4, block the riskiest 1% / 2% within each period, and **remove** blocked payments from training (a blocked payment never gets an outcome). Final training set = period 1 + unblocked 2–4.
- Run `--sample 0.1` first (fast check), then full data.
- `results/label_damage.csv`: scenario, level, seed, sample_frac, n_train, train_fraud, labels_changed_or_removed, pr_auc, recall_top1, value_top1, value_top1_usd, and the deltas vs clean.
- Per-row test scores → `results/predictions/*.parquet` (git-ignored, re-creatable) for the bootstrap in step 7.

### Step 6: Test fixes
**Result** (`results/fixes.csv`; 28 runs, 5 parallel Kaggle jobs). Mean over seeds, test period:
- **Late → drop newest N days: works.** PR-AUC 0.384→0.493 (15 d), 0.365→0.469 (30 d), 0.271→0.451 (60 d), winning back 86% / 72% / 75% of the lost PR-AUC. Fraud $ caught in the top 1% +$4,786 / +$4,802 / +$8,305 a month vs the damaged model, which is 49% / 36% / 45% of the dollar loss.
- **Missing → reweight classes: fails.** PR-AUC is lower than the damaged model at every level (−0.010 on average). Dollars are unchanged or lower. Reweighting cannot tell which "genuine" labels are really hidden fraud.
- **Blocked → release 5%, weight 20: mixed.** PR-AUC slightly up (0.497→0.504, 0.493→0.497). Dollars fall vs the damaged model (−$6.3k / −$5.9k) but stay above clean, because blocking had not cost dollars in the first place.
- `recovered_*` is left blank when the damaged model was not worse than clean (nothing to win back). Per-seed ratios with tiny losses are unstable, so Step 7 uses bootstrap deltas instead.
**Build** `src/frl/fixes.py` + `src/frl/run_fixes.py`
- **Late → drop the newest 15 / 30 / 60 days** of training (both classes). Less data, but no false "genuine" labels.
- **Missing → class reweighting** (balanced weights computed on the damaged labels). Honest expectation: reweighting does not undo label flips, so it may fail. If it fails, report it.
- **Blocked → let a random 5% of blocked payments through.** They get real labels and weight 1/0.05 = 20 (inverse-propensity weighting); the other 95% stay removed. Seeds 0–4.
- `results/fixes.csv`: problem, level, fix, seed, metrics, delta_vs_damaged, delta_vs_clean, and `recovered_share = (fix − damaged) / (clean − damaged)`. Failed fixes are kept in the table.

### Step 7: Confidence intervals and charts
**Result** (`results/bootstrap_ci.csv`: 1000 paired resamples, seed 42, run locally in about 5.5 min, not the 30 s estimated. `delta` = observed test difference, CI = bootstrap 2.5–97.5 percentiles):
- **Damage vs clean (PR-AUC):** every label problem is a clear loss. Late −0.126 / −0.145 / −0.239. Missing −0.014 / −0.030 / −0.050. Blocked −0.013 / −0.017.
- **Damage vs clean (fraud $ in top 1%):** late 30 d −$13,306 [−20,569, −6,428] and 60 d −$18,504 [−26,716, −12,209] are clear. Late 15 d −$9,832 is *not clear* [−17,786, +491]. Missing 5/15% and blocked show clear *gains* in $ (e.g. blocked 1% +$9,948). Missing 30% is not clear.
- **Fix vs damaged:** drop-newest-days is clear on PR-AUC at all levels (+0.109 / +0.105 / +0.180). In $ it is clear for 30 d (+$4,802 [40, 10,246]) and 60 d (+$8,305 [3,044, 14,235]), not for 15 d. Reweighting is a clear PR-AUC *loss* at every level, with no clear $ change. Release-5% is clear only on PR-AUC for top 1% (+0.006), and a clear $ drop for top 2%.
- **Caveat:** the intervals cover test-sample noise only, not retraining noise (one clean model). The $ gains from missing/blocked damage probably reflect how unstable a 1%-budget dollar metric is for a single model, not a real benefit.
- Charts: `results/figures/damage_by_problem.png`, `results/figures/value_recovered_by_fix.png`.
- `src/frl/ci.py`: paired bootstrap, B = 1000, seed 42, on test rows. Each resample scores *both* models on the same rows. Reported: ΔPR-AUC and Δ fraud value caught (share and $), with 95% CI from the 2.5 / 97.5 percentiles. For seeded scenarios, the delta is averaged over the 5 seeds inside each resample.
- `clear = CI excludes 0`. Anything not clear is said plainly.
- `results/bootstrap_ci.csv`, `results/figures/damage_by_problem.png` and `results/figures/value_recovered_by_fix.png` (with CI error bars).

### Step 8: Report and README
**Done:** `reports/risk_report.md` (one page, about 550 words: bottom line, results tables, recommendation, limits) and the full `README.md`. Every figure comes from `results/key_numbers.json` (399 values derived by `python -m frl.key_numbers`). `python -m frl.check_numbers` confirms that every number in both documents matches results/. It already caught two rounding slips: $8,304 → $8,305, and validation PR-AUC 0.606 → 0.605.
- `reports/risk_report.md`: one page for a risk manager covering the finding, the $ impact, the recommendation and the limits.
- `README.md`: question, data, method, results table, both charts, how to run (`make setup && make all`), and limitations. It states clearly that **the label problems are simulated** and **the card ID is approximate**.
- Every number is copied from `results/`, with the source file named.

### Step 9: Final check
**Result:**
- **Full rerun from scratch** (2026-12-31, 13:33–14:35). Locally: deleted the DB, ran `make data quality features`. On Kaggle: all 11 training jobs (baseline, 5 damage parts, 5 fix parts). Then `make analysis` locally.
  - `baseline.csv`, `best_model.json`, `leakage_check.csv`, `feature_summary.csv`, `label_damage*.csv`, `fixes.csv`, `bootstrap_ci.csv`, `key_numbers.json` and both charts are **identical** to the committed versions.
  - Only the `fit_seconds` timings in `baseline_grid.csv` differ, as expected, so the committed file was kept.
- **Fixed:**
  - Three quality queries sorted tied rows in a random order, so the notebook differed between runs. Added tiebreaks; the outputs are now identical across runs.
  - Kaggle jobs now return only files they wrote, never the bundled copies.
  - Import order in `label_damage.py`.
- **Leakage review:** thresholds use training data only. The test period is never trained on. Encoders are fitted inside the pipeline. Features are tested. Parts are checked to cover the same test rows. Added a limitation: model settings are fixed at the clean-label choice.
- **Numbers check:** every number in the README and report matches results/.
- `make clean && make all` from scratch, then `make test`.
- A leakage review (features, splits, fixes use only training info).
- A numbers check: a script confirms that every number in the README and report matches `results/`.
- Then 10 interview questions, one at a time, with corrections.

### Step 10: Publish
**Done (2026-12-31):**
- The full git history contains no data, database, Kaggle token, GitHub token or personal email; the only file in `data/` is `.gitkeep`.
- 10+ commits, all by surjit10 (noreply address), with no co-author trailers. GitHub lists surjit10 as the only contributor.
- The repo is public at https://github.com/surjit10/fraud-label-reliability.
- After the project, regenerate the Kaggle API token (it was shown in chat).
- `git ls-files` contains no `data/`, `.duckdb`, `.env` or keys, and a grep finds no tokens.
- Push to `github.com/surjit10/fraud-label-reliability` (public), then share the link.

---

## 6. Decision log (simple explanations for interviews)

| # | Decision | Why, in simple words |
|---|---|---|
| D1 | Project venv + pinned versions | Anyone can rebuild the same environment, so results repeat exactly. |
| D2 | `src/` package + `Makefile` | Logic lives in one importable place, and each step runs with one command. |
| D3 | DuckDB for data prep | It runs SQL straight on large CSVs on a laptop, with no server to set up. |
| D4 | Data and the DB file are git-ignored | Kaggle data cannot be redistributed, and it is large. |
| D5 | Single contributor, no AI trailers | The owner is the sole author of the repo. |
| D6 | Repo commit email = GitHub noreply address | Commits always link to the surjit10 account, and no personal email is made public. |
| D7 | Project Jupyter kernel `frl` inside `.venv` | The machine's default `python3` kernel points at another project's venv. A named kernel makes notebooks always run with this project's libraries. |
| D8 | `read_csv(sample_size = -1)` | DuckDB guesses column types from a sample. Some columns are empty for thousands of rows, so we scan the whole file to avoid wrong types. |
| D9 | `has_identity` flag in `txn` | It separates "no identity row at all" from "identity row with a blank field". Those are different situations, and fraud rates may differ. |
| D10 | Named SQL blocks (`-- name: x`) | All checks live in one SQL file, and the notebook loops over them. That gives one source of truth and no SQL inside Python. |
| D11 | `FRL_DB` environment override | Tests run the same SQL on a tiny made-up database, never on the real data. |
| D12 | "Key numbers" cell before each summary | Any derived figure (ratio, share) is computed in code, never worked out by hand. |
| D13 | Only the two `train_*` files are extracted from the Kaggle zip | Kaggle's test files have no labels, so they are never on disk for this project. |
| D14 | `RANGE … 1 PRECEDING` window, not `ROWS` | 17,191 payments share a second with another payment. `ROWS` would let a same-second payment count as "earlier" depending on row order. `RANGE` on seconds counts only payments at least 1 s earlier. |
| D15 | Card parts cast to whole numbers, missing → `NA` | `card2=150.0` and `150` become the same text, and a missing part never silently merges with a real value. |
| D16 | Tests proven by planted leaks | A test that cannot fail proves nothing. We broke the SQL three ways and the tests caught each one. |
| D17 | SQL placeholders are `{{name}}` | `${name}` clashed with `$` in SQL regexes. Double braces never appear in our SQL, and a missing value raises an error. |
| D18 | Recall is reported next to its ceiling | With 1% of payments flagged and about 3.5% fraud, at most about 29% of fraud can be caught. A recall of 0.25 is close to the best possible, not "bad". |
| D19 | Tuned models are scored on test only once, for the chosen settings | If test scores guided any choice, test would become a second validation set and the reported score would be optimistic. |
| D20 | Logistic regression uses `alpha` (= 1/C) | scikit-learn 1.10 deprecates `C`. Same results, no warning, and real warnings (such as "did not converge") stay visible. |
| D21 | Single-feature PR-AUC as a leakage smoke test | If one input alone ranked fraud almost perfectly, it would probably encode the answer. |
| D22 | `make baseline` depends on `make features` | Reloading the DB must never leave stale features behind. |
| D25 | `key_numbers.json` plus an automatic numbers check | Derived figures (such as "−26.9%" or "75% recovered") are computed once in code, and every number in the docs is checked against results/, so the docs cannot drift from the data. |
| D24 | Steps 5–6 split into parallel Kaggle jobs, merged locally | One fit of the best model takes about 3 min on Kaggle. Running in parallel cuts wall time about 5×. Kaggle allows at most 5 CPU jobs at once, so the tool waits for a free slot. The merge checks that every part scored the same test rows. |
| D23 | `frl.kaggle_run` packs the working code into the Kaggle script | Training runs on Kaggle (owner's rule). Packing the code means unreviewed code never has to go to GitHub first. Kaggle rebuilds the DB from the competition files, runs the step and returns `results/`. Usage: `make kaggle-<step>`, or `python -m frl.kaggle_run <name> --fetch` to re-attach to a running job. |

---

## 7. Change log
- **2026-12-31 – Step 1:** created the structure, venv, requirements, .gitignore, CLAUDE.md and this tracker, initialised git and pushed the setup at the owner's request.
- **2026-12-31 – Step 2 (in progress):** wrote the load SQL, quality checks, notebook and tests. They are tested on made-up data and waiting for the Kaggle CSVs (no Kaggle credentials on this machine). Note: DuckDB 2.0 removed `relation.fetchone()`, so use `con.execute(...).fetchone()`.
- **2026-12-31 – Step 2 (done, waiting for review):** the owner placed the Kaggle zip in `data/`. Extracted `train_transaction.csv` (590,540 × 394) and `train_identity.csv` (144,233 × 41), loaded them, ran the notebook and wrote the summary.
- **2026-12-31 – Step 3 (done, waiting for review):** card-history features using strictly earlier payments only, 5 leakage tests (including a real-data cut at day 90), checked by planting leaks. Step 2 committed locally as surjit10.
- **2026-12-31 – Step 4 (work in progress):** model table with 6 time periods, metrics, the two model pipelines, the baseline runner and tests (11 pass). The 10% dry run worked (HistGradientBoosting beat logistic regression on validation, no sign of leakage). The full local run was stopped at the owner's request, who will train on Kaggle: set `FRL_DATA=/kaggle/input/ieee-fraud-detection` and `FRL_DB=/kaggle/working/fraud.duckdb`, then run `python -m frl.load && python -m frl.features && python -u -m frl.baseline`, and copy the 4 files from `results/` back. Steps 2–4 pushed to GitHub at the owner's request.
- **2026-12-31 – Step 4 done:** Kaggle run finished at 12:09. Results checked (no leakage), committed and pushed. Steps 5–6 coded and tested locally (no training), and launched as parallel Kaggle jobs.
- **2026-12-31 – Step 5 done:** merged 5 parallel Kaggle parts, checked, committed and pushed. Step 6's 5 jobs running on Kaggle.
- **2026-12-31 – Step 6 done:** merged 5 parallel Kaggle parts, fixed the recovered-share definition (blank when there is no loss), committed and pushed.
- **2026-12-31 – Step 7 done:** bootstrap intervals and charts, deltas checked against label_damage.csv and fixes.csv (identical up to float32 rounding, < 1e-5), committed and pushed.
- **2026-12-31 – Step 8 done:** risk report, README, key_numbers.json and the numbers check (passes), committed and pushed.
- **2026-12-31 – Step 9:** full rerun reproduced every result exactly. Review fixes committed and pushed.
- **2026-12-31 – Step 10 done:** history scanned (clean), published.

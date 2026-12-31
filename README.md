# fraud-label-reliability

**Question:** How much do late, missing or blocked fraud labels hurt a fraud model, and which fix recovers the most money?

**Answer, in short:** late labels are the costly problem. With 60-day-late chargebacks, the model catches **$18,504 less fraud per month (−26.9%)** at a fixed 1% review budget. Training only on payments whose labels have settled wins back **75% of the lost PR-AUC** and **$8,305 per month**. Missing labels and blocked payments lowered PR-AUC but did not cost fraud dollars at this budget, and class reweighting, the usual fix for missing labels, **made the model worse**.

> ⚠️ **The label problems are simulated** (the dataset's labels are complete), and **the card ID is approximate**. See [Limitations](#limitations).

One-page summary for a risk manager: [reports/risk_report.md](reports/risk_report.md).

## Results

All figures are on the **test month** (period 6: 87,370 payments, $465,587 of fraud, 874 alerts at the 1% budget). They come from [results/](results/), and 95% intervals are paired bootstrap ([results/bootstrap_ci.csv](results/bootstrap_ci.csv)).

**Baseline** ([results/baseline.csv](results/baseline.csv)): HistGradientBoosting, chosen on validation PR-AUC (0.605), reaches test PR-AUC **0.510** and catches **14.8%** of fraud dollars ($68,804) in the riskiest 1%. Logistic regression reaches 0.282 and 6.8%.

**Damage** ([results/label_damage.csv](results/label_damage.csv), training labels damaged, true test labels):

| Label problem | PR-AUC (clean 0.510) | Change in fraud $ caught per month (95% CI) |
|---|---|---|
| Late 15 days | 0.384 | −$9,832 (−$17,786 to +$491), not clear |
| Late 30 days | 0.365 | −$13,306 (−$20,569 to −$6,428) |
| Late 60 days | 0.271 | −$18,504 (−$26,716 to −$12,209) |
| Missing 5% / 15% / 30% (5 seeds) | 0.496 / 0.481 / 0.460 | +$4,932 / +$5,901 / +$3,717 (30%: not clear) |
| Blocked top 1% / 2% | 0.497 / 0.493 | +$10,307 / +$8,283 |

**Fixes** ([results/fixes.csv](results/fixes.csv)), compared with the damaged model:

| Fix | PR-AUC change | Fraud $ change per month (95% CI) |
|---|---|---|
| Late 15 / 30 / 60 days → drop newest N days | +0.109 / +0.105 / +0.180 (86% / 72% / 75% of the loss) | +$4,786 (not clear) / +$4,802 (+$40 to +$10,246) / +$8,305 (+$3,044 to +$14,235) |
| Missing 5% / 15% / 30% → reweight classes | −0.012 / −0.006 / −0.010 (fails) | no clear change |
| Blocked top 1% / 2% → release 5%, weight 20 | +0.006 / +0.004 (2%: not clear) | −$6,268 (not clear) / −$5,873 |

![Damage by label problem](results/figures/damage_by_problem.png)
![Value recovered by each fix](results/figures/value_recovered_by_fix.png)

*Hatched bars are not statistically clear (the 95% interval crosses zero).*

**Why late labels hurt most:** they hide fraud in the newest training data, the part closest to the future. The model therefore learns that the newest fraud patterns are genuine. Missing labels are random, so the remaining fraud still shows the model what fraud looks like.

## Method

1. **Data** ([sql/01_load.sql](sql/01_load.sql), [notebooks/01_data_quality.ipynb](notebooks/01_data_quality.ipynb)): IEEE-CIS `train_transaction` LEFT JOIN `train_identity` in DuckDB, 590,540 payments with a 3.50% fraud rate. Kaggle's test files are not used (they have no labels). Data-quality checks: row counts, duplicates, missing values, and fraud rate by week, amount, card type and device.
2. **Features** ([sql/03_features.sql](sql/03_features.sql)): SQL window functions per approximate card ID (`card1|card2|card3|card5|addr1`): past payment count, time since last payment, and amount ÷ past average. They use only payments **at least one second earlier** (`RANGE … 1 PRECEDING`) and never the fraud label. [tests/test_features.py](tests/test_features.py) proves it: changing or deleting future payments and flipping labels never changes a past feature, and the tests were checked by planting leaks.
3. **Split** ([sql/04_model_table.sql](sql/04_model_table.sql)): six equal time periods. Periods 1–4 train, 5 validation, 6 test. Settings are chosen on validation only.
4. **Metrics** ([src/frl/metrics.py](src/frl/metrics.py)): PR-AUC (suited to 3.5% fraud), recall in the riskiest 1% (with its ceiling), and share and dollars of fraud value caught in the riskiest 1%, the review budget.
5. **Label damage** ([src/frl/damage.py](src/frl/damage.py)), training labels only:
   - **Late:** fraud in the newest 15/30/60 days of training is relabelled genuine.
   - **Missing:** 5/15/30% of training fraud is randomly relabelled genuine (5 seeds).
   - **Blocked:** a model trained on period 1 blocks the riskiest 1/2% of each later period, and those payments are removed from training.
6. **Fixes** ([src/frl/fixes.py](src/frl/fixes.py)):
   - **Late:** drop the newest N days.
   - **Missing:** balanced class weights.
   - **Blocked:** let a random 5% of blocked payments through and weight them by 1/0.05.
7. **Uncertainty** ([src/frl/ci.py](src/frl/ci.py)): 1,000 paired bootstrap resamples of the test month, with every model scored on the same resamples.

## How to run

```bash
make setup                       # venv, pinned requirements, frl package, Jupyter kernel
# put train_transaction.csv and train_identity.csv in data/
make data quality features       # DuckDB load, data-quality notebook, features
make test                        # unit and leakage tests
```

Model training ran on **Kaggle** (free CPU, 4 cores). [src/frl/kaggle_run.py](src/frl/kaggle_run.py) packs the code into a private Kaggle script, rebuilds the data there, runs the step and downloads `results/`. It needs the Kaggle CLI (`.venv/bin/pip install kaggle==2.2.6`), an API token in `~/.kaggle/access_token`, and the competition rules accepted.

```bash
make kaggle-baseline                                         # baseline grid
make kaggle-label-damage && make kaggle-label-damage-fetch   # label damage: 5 parallel jobs, then merge
make kaggle-fixes && make kaggle-fixes-fetch                 # fixes: 5 parallel jobs, then merge
make analysis                                                # local: bootstrap intervals, charts, key numbers
```

Without Kaggle, the same steps run locally: `make baseline label-damage`, `python -m frl.label_damage --merge`, `python -m frl.run_fixes && python -m frl.run_fixes --merge`, then `make analysis`.

## Layout

| Path | Contents |
|---|---|
| `sql/` | DuckDB SQL: load, quality checks, features, model table |
| `src/frl/` | Python package: data, models, metrics, damage, fixes, bootstrap, charts, Kaggle runner |
| `notebooks/` | Data-quality notebook |
| `tests/` | Leakage and unit tests |
| `results/` | Every number and chart used in this README and the report |
| `reports/` | One-page risk-manager report |

## Limitations

- **The label problems are simulated.** IEEE-CIS labels are complete, so late, missing and blocked labels were created on purpose. The results show the size and direction of each effect, not any real bank's losses.
- **The card ID is approximate.** `card1|card2|card3|card5|addr1` can merge two cards or split one card that changes address. Card history is also unknown before the data starts (7.3% of payments are a card's first).
- **One test month and one model setting.** At a 1% budget (874 alerts), dollar results swing with a few large frauds. The intervals cover test-sample noise, not retraining noise. That is why the dollar *gains* from missing and blocked labels should not be read as a real benefit.
- **Model settings are fixed.** They were chosen once on clean validation labels and reused for every damaged run, so only the labels change. A real team with damaged labels would also tune on damaged labels.
- The 339 anonymous `V` columns are left out for memory and clarity.

Data: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (competition rules apply; data is not redistributed here).

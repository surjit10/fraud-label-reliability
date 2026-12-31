# One command per step; later steps add their targets here.
PY := .venv/bin/python -u

.PHONY: setup test
setup:  ## create the venv and install pinned libraries + the frl package
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e .
	.venv/bin/python -m ipykernel install --sys-prefix --name frl --display-name "Python (frl)"

test:
	$(PY) -m pytest -q

# ---- Step 2: load data and run the data-quality notebook --------------------
DB := data/fraud.duckdb
NB := $(PY) -m nbconvert --to notebook --execute --inplace

$(DB): data/train_transaction.csv data/train_identity.csv sql/01_load.sql src/frl/load.py
	$(PY) -m frl.load

.PHONY: data quality
data: $(DB)

quality: $(DB)
	$(NB) notebooks/01_data_quality.ipynb

# ---- Step 3: card-history features ------------------------------------------
.PHONY: features
features: $(DB)
	$(PY) -m frl.features

# ---- Step 4: baseline models --------------------------------------------------
.PHONY: baseline
baseline: features
	$(PY) -m frl.baseline

# ---- Step 5: label damage (same command, used by Kaggle) ---------------------
.PHONY: label-damage
label-damage: features
	$(PY) -m frl.label_damage

# ---- Training runs on Kaggle (owner's rule: never train on this computer) ----
KAGGLE_RUN := $(PY) -m frl.kaggle_run
.PHONY: kaggle-baseline kaggle-label-damage kaggle-label-damage-fetch
kaggle-baseline:
	$(KAGGLE_RUN) baseline "python -m frl.baseline"

# Step 5 as five parallel Kaggle jobs (~6 fits each); fetch them all, then merge the parts locally.
LD := python -m frl.label_damage
LD_JOBS := ld-sample ld-clean-late ld-blocked-m4 ld-missing-01 ld-missing-23
kaggle-label-damage:
	$(KAGGLE_RUN) ld-sample      "$(LD) --part all --sample 0.1" --no-wait
	$(KAGGLE_RUN) ld-clean-late  "$(LD) --part clean-late --only clean late" --no-wait
	$(KAGGLE_RUN) ld-blocked-m4  "$(LD) --part blocked-m4 --only blocked missing --seeds 4" --no-wait
	$(KAGGLE_RUN) ld-missing-01  "$(LD) --part missing-01 --only missing --seeds 0 1" --no-wait
	$(KAGGLE_RUN) ld-missing-23  "$(LD) --part missing-23 --only missing --seeds 2 3" --no-wait

kaggle-label-damage-fetch:
	for j in $(LD_JOBS); do $(KAGGLE_RUN) $$j --fetch || exit 1; done
	$(PY) -m frl.label_damage --merge

# Step 6 as five parallel Kaggle jobs; needs results/label_damage.csv before the merge.
FX := python -m frl.run_fixes
FX_JOBS := fx-late-m4 fx-missing-01 fx-missing-23 fx-blocked-01 fx-blocked-234
.PHONY: kaggle-fixes kaggle-fixes-fetch
kaggle-fixes:
	$(KAGGLE_RUN) fx-late-m4     "$(FX) --part late-m4 --only late missing --seeds 4" --no-wait
	$(KAGGLE_RUN) fx-missing-01  "$(FX) --part missing-01 --only missing --seeds 0 1" --no-wait
	$(KAGGLE_RUN) fx-missing-23  "$(FX) --part missing-23 --only missing --seeds 2 3" --no-wait
	$(KAGGLE_RUN) fx-blocked-01  "$(FX) --part blocked-01 --only blocked --seeds 0 1" --no-wait
	$(KAGGLE_RUN) fx-blocked-234 "$(FX) --part blocked-234 --only blocked --seeds 2 3 4" --no-wait

kaggle-fixes-fetch:
	for j in $(FX_JOBS); do $(KAGGLE_RUN) $$j --fetch || exit 1; done
	$(PY) -m frl.run_fixes --merge

# ---- Steps 7-8: confidence intervals, charts, key numbers (local, no training) ----
.PHONY: analysis
analysis:
	$(PY) -m frl.ci
	$(PY) -m frl.charts
	$(PY) -m frl.key_numbers

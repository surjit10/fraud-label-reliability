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

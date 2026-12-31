# One command per step; later steps add their targets here.
PY := .venv/bin/python

.PHONY: setup test
setup:  ## create the venv and install pinned libraries + the frl package
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e .

test:
	$(PY) -m pytest -q

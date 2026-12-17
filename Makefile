PY ?= python3
ifeq ($(wildcard .venv/bin/python),)
  PYBIN := $(PY)
else
  PYBIN := .venv/bin/python
endif

.PHONY: install test lint format run-ui benchmark datasets

install:
	python3.11 -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -e ".[dev]"

test:
	$(PYBIN) -m pytest

lint:
	$(PYBIN) -m ruff check src tests app benchmark
	$(PYBIN) -m ruff format --check src tests app benchmark

format:
	$(PYBIN) -m ruff format src tests app benchmark
	$(PYBIN) -m ruff check --fix src tests app benchmark

run-ui:
	$(PYBIN) -m streamlit run app/streamlit_app.py

benchmark:
	$(PYBIN) benchmark/run_benchmark.py --fake

datasets:
	$(PYBIN) benchmark/generate_datasets.py

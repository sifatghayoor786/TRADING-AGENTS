PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: venv install dev test lint format backtest walkforward paper doctor clean

venv:
	python3.11 -m venv .venv

install: venv
	$(PIP) install -e ".[dev]"

dev: install

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

format:
	$(PY) -m ruff check --fix src tests
	$(PY) -m ruff format src tests

doctor:
	$(PY) -m aegis_omega.cli doctor

backtest:
	$(PY) -m aegis_omega.cli backtest --bars 8000

walkforward:
	$(PY) -m aegis_omega.cli walk-forward --bars 8000

paper:
	$(PY) -m aegis_omega.cli paper

clean:
	rm -rf .pytest_cache **/__pycache__ aegis.db aegis.db-wal aegis.db-shm reports

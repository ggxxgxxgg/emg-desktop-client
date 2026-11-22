PYTHON ?= /mnt/ext_drive/dev-envs/conda/envs/emg-desktop-client/bin/python

.PHONY: check lint test smoke

check:
	"$(PYTHON)" scripts/check.py

lint:
	"$(PYTHON)" -m compileall -q src tests
	"$(PYTHON)" -m ruff check src tests

test:
	QT_QPA_PLATFORM=offscreen PYTHONPATH=src "$(PYTHON)" -m pytest -q

smoke:
	QT_QPA_PLATFORM=offscreen PYTHONPATH=src "$(PYTHON)" -m emg_client --headless-smoke

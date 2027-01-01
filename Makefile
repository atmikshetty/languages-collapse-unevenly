# Reproduce the paper's numbers and figures from the released results (CPU only).
#   make test        all tests, including exact regeneration of the numbers and figures
#   make test-fast   the tests without the regeneration step
#   make numbers     regenerate results/derived/ and results/numbers/
#   make figures     regenerate figures/
#   make configs     export configs/*.json from src/collapse/config.py

PYTHON ?= python
export PYTHONPATH := $(CURDIR)/src:$(CURDIR)
export MPLBACKEND := Agg

.PHONY: all test test-fast numbers figures configs

all: numbers figures test

test:
	$(PYTHON) -m pytest -q tests

test-fast:
	$(PYTHON) -m pytest -q -m "not reproduce" tests

numbers:
	$(PYTHON) analysis/r120m_compare.py
	$(PYTHON) analysis/seed1_large_compare.py
	$(PYTHON) analysis/analysis_main.py
	$(PYTHON) analysis/analysis_v2.py
	$(PYTHON) analysis/gpu_numbers.py
	$(PYTHON) analysis/exposure_endpoints.py
	$(PYTHON) analysis/exposure_numbers.py
	$(PYTHON) analysis/analysis_mechanism.py
	$(PYTHON) analysis/qwen05_endpoints.py
	$(PYTHON) analysis/qwen05_numbers.py
	$(PYTHON) analysis/exposure_h_endpoints.py
	$(PYTHON) analysis/exposure_h_numbers.py
	$(PYTHON) analysis/qwen05_long_endpoints.py
	$(PYTHON) analysis/qwen05_long_numbers.py
	$(PYTHON) analysis/qwen3b_endpoints.py
	$(PYTHON) analysis/qwen3b_numbers.py
	$(PYTHON) analysis/seeds_k_endpoints.py
	$(PYTHON) analysis/seeds_k_numbers.py
	@git diff --stat -- results/derived results/numbers || true

figures:
	$(PYTHON) figures/make_figures.py
	$(PYTHON) figures/make_figure_mechanism.py

configs:
	$(PYTHON) tools/export_configs.py

.PHONY: paper-ja clean-paper figs

PYTHON := /opt/homebrew/opt/python@3.11/bin/python3.11

figs:
	$(PYTHON) scripts/plot_regge_benchmark.py
	$(PYTHON) scripts/02_plot_nonyk_kinks.py

paper-ja:
	cd paper && latexmk -lualatex -interaction=nonstopmode M2026F-ja.tex

clean-paper:
	cd paper && latexmk -C M2026F-ja.tex

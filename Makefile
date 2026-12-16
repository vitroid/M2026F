.PHONY: all test benchmarks defects figs paper-ja paper-en clean-paper

PYTHON := /opt/homebrew/opt/python@3.11/bin/python3.11

all: test benchmarks defects figs paper-ja paper-en

test:
	$(PYTHON) -m unittest discover -s tests -v

benchmarks:
	$(PYTHON) scripts/01_run_fk_benchmarks.py

defects:
	$(PYTHON) scripts/02_puckering_and_defects.py

figs:
	$(PYTHON) scripts/03_plot_major_skeleton.py
	$(PYTHON) scripts/plot_regge_benchmark.py
	$(PYTHON) scripts/02_plot_nonyk_kinks.py

paper-ja:
	cd paper && latexmk -lualatex -interaction=nonstopmode M2026F-ja.tex

paper-en:
	cd paper && latexmk -pdf -interaction=nonstopmode M2026F-en.tex

clean-paper:
	cd paper && latexmk -C M2026F-ja.tex M2026F-en.tex

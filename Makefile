# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
#
# No dependencies, no network, no GPU.  `make` is the whole install step.

PYTHON ?= python3

.PHONY: all test tables check bench selftest clean paper install uninstall

all: test check

## test: the 73 contract assertions, recomputed from data/raw
test:
	$(PYTHON) -m unittest discover -s tests -v

## tables: regenerate every number the paper quotes
tables:
	$(PYTHON) src/reproduce.py

## check: fail if a quoted number moved out of its tolerance
check:
	$(PYTHON) src/reproduce.py --check

## selftest: the admission controller's own 13 arithmetic assertions
selftest:
	$(PYTHON) src/admission.py --self-test

## bench: what the CI runs; identical to test plus check, unverbose
bench:
	$(PYTHON) -m unittest discover -s tests
	$(PYTHON) src/reproduce.py --check > /dev/null

## paper: a PDF, if pandoc is installed; the markdown is the source of truth
paper:
	@if command -v pandoc >/dev/null 2>&1; then \
	    pandoc PAPER.md -o PAPER.pdf --pdf-engine=xelatex \
	        -V geometry:margin=1in -V fontsize=11pt; \
	else \
	    echo "pandoc not installed; PAPER.md is the source of truth"; \
	fi

## install: link the skill and the CLI into every detected agent harness
install:
	./install.sh

## uninstall: remove only the links that point into this checkout
uninstall:
	./install.sh --uninstall

clean:
	rm -rf src/__pycache__ tests/__pycache__
	rm -rf hetero-out

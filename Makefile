.PHONY: run test bench serve docker-build docker-run

PYTHON ?= python

run:
	$(PYTHON) run.py run

test:
	$(PYTHON) -m pytest

bench:
	$(PYTHON) run.py bench

serve:
	$(PYTHON) run.py serve

docker-build:
	docker build -t yubi-bond-engine:1.0.0 .

docker-run: docker-build
	docker run --rm yubi-bond-engine:1.0.0

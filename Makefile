.ONESHELL:
ENV_PREFIX=$(shell python -c "if __import__('pathlib').Path('.venv/bin/pip').exists(): print('.venv/bin/')")

.PHONY: help
help:             	## Show the help.
	@echo "Usage: make <target>"
	@echo ""
	@echo "Targets:"
	@fgrep "##" Makefile | fgrep -v fgrep

.PHONY: venv
venv:			## Create a virtual environment
	@echo "Creating virtualenv ..."
	@rm -rf .venv
	@python3 -m venv .venv
	@./.venv/bin/pip install -U pip
	@echo
	@echo "Run 'source .venv/bin/activate' to enable the environment"

.PHONY: install
install:		## Install dependencies
	pip install -r requirements-dev.txt
	pip install -r requirements-test.txt
	pip install -r requirements.txt

STRESS_URL = https://challenge-mle-api-945078284144.us-central1.run.app
.PHONY: stress-test
stress-test:
	# change stress url to your deployed app 
	mkdir -p reports
	locust -f tests/stress/api_stress.py --print-stats --html reports/stress-test.html --run-time 60s --headless --users 100 --spawn-rate 1 -H $(STRESS_URL)

.PHONY: model-test
model-test:			## Run tests and coverage
	mkdir -p reports
	cd tests && python -m pytest --cov-report term --cov-report html:../reports/model-html --cov-report xml:../reports/model-coverage.xml --junitxml=../reports/model-junit.xml --cov=challenge model

.PHONY: api-test
api-test:			## Run tests and coverage
	mkdir -p reports
	cd tests && python -m pytest --cov-report term --cov-report html:../reports/api-html --cov-report xml:../reports/api-coverage.xml --junitxml=../reports/api-junit.xml --cov=challenge api

.PHONY: evaluate
evaluate:		## Held-out evaluation, random and chronological
	python -m challenge.evaluate

.PHONY: build
build:			## Build the container image
	docker build -t challenge-mle-api .

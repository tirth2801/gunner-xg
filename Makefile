.PHONY: help install data scrape rebuild eda baseline notebook test lint format check clean-processed

help:
	@echo "install    install dependencies into .venv"
	@echo "data       scrape what's missing, then build data/raw/shots.parquet"
	@echo "scrape     fetch raw match JSON only (slow, resumable, cached)"
	@echo "rebuild    rebuild the Parquet from cached JSON, no network"
	@echo "eda        conversion rates by situation, body part and season"
	@echo "baseline   fit and score the PR 2 base-rate baseline"
	@echo "notebook   re-execute notebooks/02-eda-and-baseline.ipynb in place"
	@echo "test       run the test suite"
	@echo "lint       ruff check"
	@echo "format     ruff format"
	@echo "check      lint + test"

install:
	uv sync

data:
	uv run gunner-xg data

scrape:
	uv run gunner-xg scrape

rebuild:
	uv run gunner-xg data --skip-scrape

eda:
	uv run gunner-xg eda

baseline:
	uv run gunner-xg baseline

# Executed in place so the committed notebook always shows outputs that match the
# code above them - a notebook whose cells were run in some other order is exactly
# the failure mode lesson 01 is about.
notebook:
	uv run jupyter nbconvert --to notebook --execute --inplace \
		notebooks/02-eda-and-baseline.ipynb

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint test

# data/raw is never a target here on purpose: it costs ~4,500 requests to Understat
# and nothing in this repo should be able to delete it by accident.
clean-processed:
	rm -rf data/processed

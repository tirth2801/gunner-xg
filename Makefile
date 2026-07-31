.PHONY: help install data scrape rebuild test lint format check clean-processed

help:
	@echo "install    install dependencies into .venv"
	@echo "data       scrape what's missing, then build data/raw/shots.parquet"
	@echo "scrape     fetch raw match JSON only (slow, resumable, cached)"
	@echo "rebuild    rebuild the Parquet from cached JSON, no network"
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

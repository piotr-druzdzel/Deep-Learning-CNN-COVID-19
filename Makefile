.DEFAULT_GOAL := help
.PHONY: help setup data experiments figures report all test lint format typecheck ci

help: ## Show this list
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

data: ## Download the seven datasets (about 6 GB) and decode them once
	uv run covid-cxr download
	uv run covid-cxr prepare

experiments: ## Run the three experiments (about 45 minutes on an Apple M-series GPU)
	uv run covid-cxr run all

figures: ## Draw the figures of the README from results/
	uv run covid-cxr figures

report: ## Write the numbers of results/ into the README
	uv run covid-cxr report

all: data experiments figures report ## Everything, from the downloads to the README

test: ## Run the tests
	uv run pytest

lint: ## Lint and check the formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix what the linter can fix and reformat
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Check the types
	uv run mypy

ci: lint typecheck test ## Everything the CI runs
	uv run covid-cxr report --check

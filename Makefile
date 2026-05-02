.PHONY: help install install-dev test test-unit test-integration coverage lint format typecheck clean build docs serve-docs pre-commit

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install package dependencies
	pip install -e .

install-dev:  ## Install package with development dependencies
	pip install -e ".[dev,docs,performance]"

test:  ## Run all tests
	pytest

test-unit:  ## Run unit tests only
	pytest tests/unit -m "not slow"

test-integration:  ## Run integration tests only
	pytest tests/integration -m "not slow"

test-slow:  ## Run slow tests (including external integrations)
	pytest -m "slow"

coverage:  ## Run tests with coverage report
	pytest --cov=iceberg_detector --cov-report=html --cov-report=term

lint:  ## Run linting (ruff check)
	ruff check src tests

format:  ## Format code with black and ruff
	black src tests
	ruff check --fix src tests

typecheck:  ## Run type checking with mypy
	mypy src

check: lint typecheck test  ## Run all checks (lint, typecheck, test)

clean:  ## Clean build artifacts and cache
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	find . -type d -name __pycache__ -delete
	find . -name "*.pyc" -delete

build:  ## Build the package
	python -m build

docs:  ## Build documentation
	@echo "Docs are Markdown-only. Open ./docs/*.md directly."

serve-docs:  ## Serve documentation locally
	@echo "No HTML build available. Open ./docs/*.md directly."

pre-commit-install:  ## Install pre-commit hooks
	pre-commit install

pre-commit:  ## Run pre-commit on all files
	pre-commit run --all-files

# Development workflow shortcuts
dev-setup: install-dev pre-commit-install  ## Complete development setup

dev-check: format typecheck test  ## Quick development checks

# Data and model management
download-sample-data:  ## Download sample data for testing
	@echo "Downloading sample data..."
	mkdir -p data/samples
	# Add data download commands here

train-models:  ## Train models on sample data
	@echo "Training models..."
	# Add model training commands here

# Deployment targets (future use)
deploy-staging:  ## Deploy to staging environment
	@echo "Deploying to staging..."

deploy-prod:  ## Deploy to production environment
	@echo "Deploying to production..."

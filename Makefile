.PHONY: help install dev build run test lint format clean logs shell sync-tools sync-tools-full sync-tools-dry sync-tools-full-dry populate-tools

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies using uv (in Docker)
	@echo "Installing dependencies in Docker..."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 uv pip install -e ."

dev: ## Install development dependencies (in Docker)
	@echo "Installing development dependencies in Docker..."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 uv pip install -e '.[dev]'"

build: ## Build Docker containers
	@echo "Building Docker containers..."
	@docker-compose build

run: ## Run the application in Docker
	@echo "Starting FastAPI application in Docker..."
	@docker-compose up app

test: ## Run tests (in Docker)
	@echo "Running tests in Docker..."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 pytest"

lint: ## Run linting (in Docker)
	@echo "Running linting in Docker..."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 ruff check ."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 mypy app/"

format: ## Format code (in Docker)
	@echo "Formatting code in Docker..."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 black ."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 ruff check --fix ."

clean: ## Clean up generated files (in Docker)
	@echo "Cleaning up in Docker..."
	@docker-compose run --rm app sh -c "find . -type f -name '*.pyc' -delete && find . -type d -name '__pycache__' -delete && find . -type d -name '*.egg-info' -exec rm -rf {} + && rm -rf .pytest_cache .mypy_cache .coverage htmlcov/"

logs: ## View Docker Compose logs
	@docker-compose logs -f

shell: ## Open an interactive shell inside the Docker container
	@echo "Opening shell in Docker container..."
	@docker-compose run --rm app bash

sync-tools: ## Sync tools from registry to database (incremental)
	@echo "Syncing tools from registry to database (incremental)..."
	@docker-compose exec app python scripts/sync_tool_catalog.py

sync-tools-full: ## Full refresh - delete all tools and reload from registry
	@echo "Full refresh - deleting all tools and reloading from registry..."
	@docker-compose exec app python scripts/sync_tool_catalog.py --full-refresh

sync-tools-dry: ## Dry run - show what tools would be synced without making changes
	@echo "Dry run - showing what tools would be synced..."
	@docker-compose exec app python scripts/sync_tool_catalog.py --dry-run

sync-tools-full-dry: ## Dry run for full refresh
	@echo "Dry run for full refresh..."
	@docker-compose exec app python scripts/sync_tool_catalog.py --full-refresh --dry-run

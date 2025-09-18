.PHONY: help install dev run test lint format clean docker-build docker-up docker-down docker-logs docker-shell

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies using uv (in Docker)
	@echo "Installing dependencies in Docker..."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 uv pip install -e ."

dev: ## Install development dependencies (in Docker)
	@echo "Installing development dependencies in Docker..."
	@docker-compose run --rm app sh -c "UV_NO_CONFIG=1 uv pip install -e '.[dev]'"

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

docker-build: ## Build Docker image
	@echo "Building Docker image..."
	@docker-compose build

docker-up: ## Start services with Docker Compose
	@echo "Starting services..."
	@docker-compose up -d

docker-down: ## Stop services
	@echo "Stopping services..."
	@docker-compose down

docker-logs: ## View logs
	@docker-compose logs -f

docker-shell: ## Get shell in container
	@docker-compose exec app /bin/bash

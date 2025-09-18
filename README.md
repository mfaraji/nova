# Personal Engineering Manager Agent

A Python 3.12 FastAPI + LangGraph backend for a Personal EM Agent, running locally.

## Features

- **FastAPI** web framework with async support
- **LangGraph** multi-agent orchestration
- **LangChain Community** tools for integrations
- **SQLite** for local data persistence
- **Docker** containerized development
- **Structured JSON logging** with request/session tracking

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- Docker and Docker Compose (optional)

### Local Development

1. **Clone and setup:**
   ```bash
   cp env.example .env
   ```

2. **Install dependencies:**
   ```bash
   make install
   # or manually: UV_NO_CONFIG=1 uv pip install -e .
   ```

3. **Run the application:**
   ```bash
   make run
   # or manually: UV_NO_CONFIG=1 uvicorn app.main:app --reload --host 0.0.0.0 --port 8080
   ```

4. **Test the health endpoint:**
   ```bash
   curl http://localhost:8080/healthz
   # Should return: {"status": "ok", "version": "0.1.0"}
   ```

### Docker Development

1. **Build and start services:**
   ```bash
   make docker-build
   make docker-up
   ```

2. **View logs:**
   ```bash
   make docker-logs
   ```

3. **Get shell access:**
   ```bash
   make docker-shell
   ```

### Available Commands

- `make help` - Show all available commands
- `make install` - Install dependencies
- `make dev` - Install development dependencies
- `make run` - Run the application locally
- `make test` - Run tests
- `make lint` - Run linting (ruff + mypy)
- `make format` - Format code (black + ruff --fix)
- `make clean` - Clean up generated files

## Configuration

Copy `env.example` to `.env` and configure:

- **APP_ENV**: `dev` or `prod`
- **MODEL_PROVIDER**: `MOCK`, `OPENAI`, `VERTEX`, or `GEMINI`
- **OPENAI_API_KEY**: Your OpenAI API key
- **JIRA_***: Atlassian Jira configuration
- **CONFLUENCE_***: Atlassian Confluence configuration
- **GOOGLE_CREDENTIALS_JSON_PATH**: Google service account credentials

## API Endpoints

- `GET /healthz` - Health check
- `GET /config` - Configuration and feature flags (coming soon)

## Architecture

```
agent-manager-backend/
├── app/
│   ├── main.py          # FastAPI application
│   ├── config.py        # Settings and configuration
│   ├── logging.py       # JSON logging setup
│   ├── dependencies.py  # FastAPI dependencies
│   ├── routes/          # API route handlers
│   ├── services/        # Business logic (agents, tools, scheduler)
│   ├── models/          # SQLAlchemy database models
│   ├── schemas/         # Pydantic request/response models
│   └── utils/           # Utility functions
├── alembic/             # Database migrations
├── Dockerfile           # Container definition
├── docker-compose.yml   # Local development stack
├── pyproject.toml       # Dependencies and tool configuration
└── Makefile            # Development commands
```

## Development Notes

- Uses **uv** for fast dependency management
- **UV_NO_CONFIG=1** environment variable prevents private registry issues
- Commands should be run inside Docker container for consistency
- No tests are created by default (per user preference)
- Structured JSON logging with request/session context tracking

-include docker/.env
export NVIDIA_API_KEY

# macOS SSL cert fix
CERT := $(shell .venv/bin/python -c "import certifi; print(certifi.where())" 2>/dev/null)
_ENV = SSL_CERT_FILE=$(CERT) REQUESTS_CA_BUNDLE=$(CERT) NVIDIA_API_KEY=$(NVIDIA_API_KEY)

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n",$$1,$$2}' | sort

# ── Local Dev ──

install: ## Install all dev + integration dependencies
	uv pip install -e ".[dev,langgraph,server]"

lint: ## Run ruff + mypy
	.venv/bin/ruff check app config integrations tests
	.venv/bin/mypy app integrations --ignore-missing-imports

fmt: ## Auto-fix lint issues
	.venv/bin/ruff check --fix app config integrations tests
	.venv/bin/ruff format app config integrations tests

test: ## Run mocked unit tests (no API key needed)
	.venv/bin/python -m pytest

test-live: ## Run adversarial tests against live NIMs (requires NVIDIA_API_KEY)
	$(_ENV) .venv/bin/python -m pytest -m live

# ── Server ──

serve: ## Start the API server locally (requires NVIDIA_API_KEY)
	$(_ENV) .venv/bin/uvicorn app.main:app --reload --port 8000

docker-build: ## Build Docker image
	docker build -f docker/Dockerfile -t multi-tenant-guardrails .

docker-up: ## Start via Docker Compose (reads docker/.env)
	docker compose -f docker/docker-compose.yml up

docker-down: ## Stop Docker Compose stack
	docker compose -f docker/docker-compose.yml down

# ── Packaging ──

build: ## Build wheel + sdist
	python -m build

clean: ## Remove build artifacts
	rm -rf dist build *.egg-info __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete

.PHONY: help install test run build up down logs clean

help:
	@echo "PaperCut Makefile"
	@echo ""
	@echo "  make install    Install server dev dependencies"
	@echo "  make test       Run server tests"
	@echo "  make run        Run server locally (uvicorn)"
	@echo "  make build      Build Docker image"
	@echo "  make up         Start docker-compose stack"
	@echo "  make down       Stop docker-compose stack"
	@echo "  make logs       Tail papercut logs"
	@echo "  make clean      Remove caches and build artifacts"

install:
	cd server && python -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt

test:
	cd server && .venv/Scripts/pytest -v

run:
	cd server && .venv/Scripts/uvicorn app.main:app --reload --port 8000

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f papercut

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf server/.venv

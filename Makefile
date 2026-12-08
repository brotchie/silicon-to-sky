.PHONY: sync lint fmt test build cli-smoke check clean

sync:
	uv sync --all-packages --extra dev

lint:
	uv run ruff check packages/ runners/ replications/
	uv run ruff format --check packages/ runners/ replications/

fmt:
	uv run ruff format packages/ runners/ replications/
	uv run ruff check --fix packages/ runners/ replications/

test:
	uv run pytest -v

build:
	uv build --all-packages

cli-smoke:
	uv run meganuts info --json > /dev/null
	uv run dr4 describe --json > /dev/null
	uv run dr4 mirror --tier 1,2 --dry-run --offline --json > /dev/null
	uv run wb describe --json > /dev/null
	uv run wb issues --json > /dev/null

check: lint test cli-smoke build

clean:
	rm -rf dist/ build/ .pytest_cache/ .ruff_cache/
	find packages -type d -name "__pycache__" -exec rm -rf {} +

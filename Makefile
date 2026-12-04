.PHONY: bootstrap lint format typecheck test verify

bootstrap:
	uv sync --locked

lint:
	uv run ruff check
	uv run ruff format --check
	tools/check-doc-frontmatter

format:
	uv run ruff check --fix
	uv run ruff format

typecheck:
	uv run pyright

test:
	uv run pytest

verify: lint typecheck test

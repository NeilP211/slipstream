.PHONY: test lint dashcheck

test:
	uv run pytest -q tests

lint:
	uv run ruff check .

dashcheck:
	uv run python tools/dashcheck.py

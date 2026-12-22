.PHONY: eval test lint

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src evals tests

eval: lint test
	.venv/bin/python -m evals.diff_eval --positions data/positions.json --mock

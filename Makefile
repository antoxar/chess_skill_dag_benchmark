.PHONY: eval test lint

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src evals tests

eval: lint test
	.venv/bin/python -m evals.diff_eval --positions data/positions.json --mock
	.venv/bin/python -m evals.open_vs_closed_eval --puzzles data/lichess_100_puzzles.json --n 20 --seed 42 --mock --out traces/open_vs_closed_mock_report.json

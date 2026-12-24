# Quick Start & CLI Reference

## Install

```bash
uv venv && uv pip install -e ".[dev]" && cp .env.example .env
```

## Verify Everything Offline (`make eval`)

Runs `ruff`, all `42` per-node & contract unit tests, and mock end-to-end evals (`0` API cost):

```bash
make eval
```

Or run linter / tests separately:

```bash
.venv/bin/ruff check src evals tests
.venv/bin/pytest -q
```

## Reproduce a Live 3-Arm Benchmark (`OpenRouter`)

Requires `OPENROUTER_API_KEY` (or `OPENAI_API_KEY`) and `stockfish` on `PATH` or `.venv/bin/stockfish`:

```bash
LLM_MOCK=0 LLM_BASE_URL=https://openrouter.ai/api/v1 LLM_MAX_TOKENS=4096 \
.venv/bin/python -m evals.open_vs_closed_eval \
  --puzzles data/lichess_100_puzzles.json --n 40 --seed 42 \
  --arms flat,flat_with_graph,dag --models openai/gpt-4.1-mini \
  --no-opening-book --reasoning --stockfish --out traces/reason_40_gpt41_mini_3arm.json
```

## Replay a Single Frozen Ply

Edit any `skills/*.SKILL.md` and replay one ply from a recorded trace without re-running the full match:

```bash
.venv/bin/python -m src.replay \
  --trace traces/match_dag_vs_ab3_20261219T221357Z.jsonl \
  --ply 46 --skill skills/tactics_forcing.SKILL.md --mock
```

# chess-skill-dag-benchmark

Most AI skills fail in the same way: everything gets stuffed into one huge prompt, so the model wastes tokens and attention on rules that don't apply to the current step. This repo tests an alternative on chess—splitting a monolithic prompt into a small deterministic graph where Python handles board state and routing (`0` LLM tokens), and the model only sees the 2–3 short skills relevant right now.

```mermaid
flowchart LR
    P["Position (FEN)"] --> OB{"Opening book?"}
    OB -->|"Yes"| BK["Book move (0 LLM tokens)"]
    OB -->|"No"| FE["Extract board features + tactics (Python, 0 tok)"]
    FE --> R["Route 2–3 short skills (<=50 lines each)"]
    R --> SK["Run active branches + compact handoff"]
    SK --> ARB["Deterministic arbiter + trace"]
```

---

## Three Core Ideas

### 1. Optimization (Cut context, call the model only when needed)
- **Prune irrelevant rules:** Instead of sending all 11 chess guides on every move (`~3,900` input tokens/move), the router sends only 2–3 relevant micro-skills. Across 9 standard models (`N=360` moves/arm), input tokens drop by **nearly half (`-47.7%`)**.
- **Solve in code first:** Deterministic chess search in Python already solves `12/40` tactical puzzles before the LLM is even called. Giving that tactical graph to a monolith (`flat_with_graph`) lifts accuracy from `27.8%` to `41.9%`, and routing it through the DAG reaches `44.2%`.
- **Small models gain the most:** Strong models can ignore noise in a long prompt; small models can't. Focusing each call on one short skill lifts `gemma-3-4b-it` **4x** over a plain monolith (`5% -> 20%`) and cuts `claude-haiku-4.5` formatting errors (`7/40 -> 2/40`).

### 2. Reproducibility & Tracking
- Every dataset (`puzzle_set_sha256`) and skill file (`sha256`) is hash-pinned.
- Every move logs a JSONL trace with the board, routed branches, proposals, and arbiter decision.
- Any single bad move can be replayed offline against an edited skill without re-running the whole match ([`docs/DEBUGGING_A_LOST_GAME.md`](docs/DEBUGGING_A_LOST_GAME.md)).

### 3. Testing & Evaluation
- **Per-node unit tests:** `make eval` runs linting, 43 unit tests covering all `19/19` graph nodes and leak checks, and an offline mock run.
- **Live 3-arm harness:** Compares `flat` (plain monolith), `flat_with_graph` (monolith + tactical graph), and `dag` (routed + pruned + tactical graph) on OpenRouter with `temperature=0.0` and Stockfish (`<= 30 cp` check).

---

## Results (`N=40` puzzles per model, OpenRouter, `--reasoning`)

| Model | `flat` | `flat_with_graph` | `dag` | Input tokens (`dag` vs graph) | Trace |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `google/gemini-3-flash-preview` | `26/40` (`65%`) | `32/40` (`80%`) | `31/40` (`78%`) | **`-47.5%`** (`+11.6%` total) | [json](traces/reason_40_3_flash_3arm.json) |
| `deepseek/deepseek-chat` | `10/40` (`25%`) | `17/40` (`43%`) | **`19/40` (`48%`)** | **`-47.9%`** (`-42.8%` total) | [json](traces/reason_40_deepseek_chat_3arm.json) |
| `openai/gpt-4.1-mini` | `10/40` (`25%`) | `19/40` (`48%`) | **`19/40` (`48%`)** | **`-48.8%`** (`-43.9%` total) | [json](traces/reason_40_gpt41_mini_4arm.json) |
| `anthropic/claude-haiku-4.5` | `13/40` (`33%`, `7` fail) | `17/40` (`43%`, `6` fail) | **`18/40` (`45%`, `2` fail)** | **`-49.3%`** (`-16.9%` total) | [json](traces/reason_40_haiku_45_4arm.json) |
| `google/gemini-2.5-flash-lite` | `10/40` (`25%`) | `17/40` (`43%`) | **`17/40` (`43%`)** | **`-45.7%`** (`-10.2%` total) | [json](traces/reason_40_flash_lite_3arm.json) |
| `openai/gpt-4o-mini` | `12/40` (`30%`) | `15/40` (`38%`) | **`17/40` (`43%`)** | **`-48.6%`** (`-44.1%` total) | [json](traces/reason_40_gpt4o_mini_4arm.json) |
| `meta-llama/llama-3.3-70b-instruct` | `8/40` (`20%`) | `15/40` (`38%`) | **`15/40` (`38%`)** | **`-46.8%`** (`-44.0%` total) | [json](traces/reason_40_llama_70b_3arm.json) |
| `openai/gpt-4.1-nano` | `9/40` (`23%`) | `16/40` (`40%`) | `15/40` (`38%`) | **`-48.4%`** (`-42.8%` total) | [json](traces/reason_40_gpt41_nano_3arm.json) |
| `google/gemma-3-4b-it` | `2/40` (`5%`) | `3/40` (`8%`) | **`8/40` (`20%`)** | **`-45.7%`** (`-40.1%` total) | [json](traces/reason_40_gemma_4b_3arm.json) |
| `nvidia/nemotron-3.5-lightning` | `2/40` (`5%`, `39` fail) | `4/40` (`10%`, `37` fail) | **`5/40` (`13%`, `36` fail)** | **`-12.0%`** (`2048`-tok cap) | [json](traces/reason_40_nemotron_lightning_3arm.json) |
| **9-Model Total** (excl. Nemotron) | `100/360` (`27.8%`) | `151/360` (`41.9%`) | **`159/360` (`44.2%`)** | **`-47.7%` in** (`-26.5%` total) | — |
| **10-Model Total** (all runs) | `102/400` (`25.5%`) | `155/400` (`38.8%`) | **`164/400` (`41.0%`)** | **`-40.0%` in** (`-13.2%` total) | — |

On a **90-ply sequential benchmark** ([`data/past_games_sequences.json`](data/past_games_sequences.json), `gemini-3-flash-preview`, non-reasoning), `dag` scores `40/90` (`44.4%`, `SF30=68`) vs `flat` `37/90` (`41.1%`, `SF30=64`) using **`-53.1%` fewer input tokens** ([trace](traces/apple_wb90_3_flash_v5_dag_graph.json)).

<details>
<summary>Example skill &amp; trace snippet</summary>

A typical skill (`skills/tactics_forcing.SKILL.md`) is ~20 lines of concrete checks, and each step logs a compact trace (`traces/match_dag_vs_ab3_20261219T221357Z.jsonl`):

```json
{
  "ply": 18,
  "active_branches": ["middlegame_attack", "tactics_forcing"],
  "selected_move": "b3c2",
  "arbiter": { "reason": "consensus" },
  "handoff_out": {
    "last_move": "b3c2",
    "summary": "Preserve the attacking light-squared bishop from exchange."
  }
}
```

</details>

---

## Model Selection, Error Profiles & What's Next

Because every model is evaluated on the same harness, you can pick the cheapest model that meets your accuracy bar—and see *how* each one fails (`dag` arm, `N=40`):

| Model | Exact / `SF30` | Format Fails | Tactical Blunders | Endgame (`N=7`) | Middlegame (`N=33`) | Best Fit & Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `google/gemini-3-flash-preview` | `31/40` / `29` | `0` | `8` | `5/7` (`106` cp) | `26/33` (`171` cp) | Best accuracy; use `--escalation-reasoning` instead of all-branch reasoning |
| `deepseek/deepseek-chat` | `19/40` / `19` | `0` | `21` | `2/7` (`558` cp) | `17/33` (`1105` cp) | Best cost/accuracy (`-42.8%` total tokens); misses deep endgames |
| `openai/gpt-4.1-mini` | `19/40` / `19` | `0` | `21` | `3/7` (`426` cp) | `16/33` (`934` cp) | Matches DeepSeek on accuracy (`-43.9%` total tokens); clean JSON |
| `anthropic/claude-haiku-4.5` | `18/40` / `17` | `2` | `20` | `1/7` (`526` cp) | `17/33` (`820` cp) | Strong middlegame; `dag` cuts format drift (`7`/`6` -> `2`), weak endgames |
| `google/gemini-2.5-flash-lite` | `17/40` / `17` | `1` | `22` | `2/7` (`508` cp) | `15/33` (`1195` cp) | Fast budget option; thinking tokens eat into savings |
| `openai/gpt-4o-mini` | `17/40` / `16` | `0` | `23` | `2/7` (`517` cp) | `15/33` (`1491` cp) | `+5 pp` lift from `dag`, `-44.1%` total tokens; misses forcing tactics |
| `meta-llama/llama-3.3-70b-instruct` | `15/40` / `14` | `1` | `24` | `0/7` (`751` cp) | `15/33` (`1432` cp) | Solid open-weights middlegame, `0/7` endgames |
| `openai/gpt-4.1-nano` | `15/40` / `15` | `0` | `25` | `3/7` (`310` cp) | `12/33` (`1881` cp) | Clean schema & decent endgames, drops sharp tactics |
| `google/gemma-3-4b-it` | `8/40` / `8` | `1` | `31` | `1/7` (`786` cp) | `7/33` (`2585` cp) | Needs `dag` (`4x` over `flat`); still too small for tactical calculation |
| `nvidia/nemotron-3.5-lightning` | `5/40` / `5` | `36` | `0` | `1/7` (`779` cp) | `4/33` (`2949` cp) | Truncates at `2048` (`36/40`); at `4096` jumps to `14/40` (`35%`, [trace](traces/reason_40_nemotron_dag_4096.json)) |

### Recommendations & Next Steps

- **For production routing:** Pair a fast non-thinking branch model (`deepseek-chat` or `gpt-4.1-mini`) with reasoning enabled *only* on arbiter conflicts (`--escalation-reasoning`), or use `gemini-3-flash-preview` when accuracy matters most.
- **Deterministic short-circuiting:** Right now `DAGRunner` still calls the LLM even when Python tactical search (`build_combination_graph`) already found a forced win (`12/40` puzzles). Skipping LLM calls on high-confidence deterministic wins (just like `opening_book`) is the clearest next optimization.
- **Calibrated Elo ladder:** [`evals/elo_ratings.py`](evals/elo_ratings.py) already implements `StockfishAnchor` (`UCI_LimitStrength`) and Bradley-Terry MLE Elo with bootstrap 95% CIs; running a multi-anchor Stockfish match (`UCI_Elo` 1320–2000) across the top models is the natural next benchmark to attach calibrated Elo ratings alongside puzzle accuracy.

---

## Trade-Offs (What Doesn't Work for Free)

- **Thinking models spend more output tokens:** When `--reasoning` is enabled on every parallel branch (`3-Flash`, `Flash-Lite`, `Haiku 4.5`), each branch thinks separately—roughly doubling output tokens (`+11.6%` total tokens on `3-Flash`). In production, keep branches non-reasoning and reserve reasoning only for arbiter escalation.
- **API latency vs. local inference:** Over remote HTTP APIs, running 2–3 branches adds round-trip latency compared to a single `flat` call. Locally, short prompts mean smaller KV-cache and faster prefill.
- **Small-sample limits:** `N=40` puzzles per model is a quick benchmark (`3/10` models reach `p < 0.05` against `flat`), and single-FEN puzzles don't test multi-ply handoffs (that's why the `N=90` sequential suite exists).

---

## Quick Start

```bash
uv venv && uv pip install -e ".[dev]" && cp .env.example .env
make eval

# Live 3-arm run via OpenRouter
LLM_MOCK=0 LLM_BASE_URL=https://openrouter.ai/api/v1 LLM_MAX_TOKENS=4096 \
.venv/bin/python -m evals.open_vs_closed_eval \
  --puzzles data/lichess_100_puzzles.json --n 40 --seed 42 \
  --arms flat,flat_with_graph,dag --models google/gemini-3-flash-preview \
  --no-opening-book --reasoning --stockfish --out traces/reason_40_3_flash_3arm.json

# Replay a single frozen ply with an edited skill
.venv/bin/python -m src.replay \
  --trace traces/match_dag_vs_ab3_20261219T221357Z.jsonl \
  --ply 46 --skill skills/tactics_forcing.SKILL.md --mock
```

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

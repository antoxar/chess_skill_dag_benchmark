# chess-skill-dag-benchmark

Most agentic skill setups either stuff every instruction into one monolithic prompt (`flat`) or append precomputed context into that same monolithic prompt (`flat_with_graph`). Both leave one big context window to arbitrate conflicting rules without per-step verification. This repo tests a **state-driven DAG architecture** on chess: Python extracts board state deterministically (`0` LLM tokens), isolates `2–3` short micro-skills (`<= 50` lines each), validates every node (`19/19`) and trace transition, and resolves branch proposals through a deterministic arbiter with single-ply backtesting.

```mermaid
flowchart LR
    IN["Start Context: FEN + prev handoff (<=240 chars)"] --> OB{"Opening book? (0 tok)"}
    OB -->|"Hit"| BK["Book move (0 LLM calls)"]
    OB -->|"Miss"| FE["Python Prep (0 tok): features + tactical graph + router (prunes 8–9 of 11 skills)"]
    FE --> SK["Isolated Branches: 2–3 calls x 1 micro-skill (<=50 lines) + leak check"]
    SK --> ARB["Arbiter (0 tok): filter refuted moves, consensus or escalation"]
    ARB --> OUT["End Output: UCI move + sanitized handoff (<=240 chars) + JSONL trace"]
```

---

## Three Core Ideas

### 1. State-Driven Optimization (Not Flat Semantic RAG)
- **Deterministic routing + branch isolation:** Instead of dumping all 11 chess guides into one `~3.7k`-token prompt, Python routes only 2–3 relevant micro-skills and runs each branch in isolation. Across 8 standard models (`N=320` moves/arm), `dag` cuts input tokens by **`-49.3%`** and total tokens by **`-34.3%`** vs `flat_with_graph`.
- **Solve in code first:** Deterministic chess search in Python (`build_combination_graph`) already solves `14/40` puzzles on the `seed=42` sample before the LLM is called. Adding that tactical graph lifts `flat` from `27.5%` to `44.4%` (`flat_with_graph`), and routing it through the DAG reaches **`48.8%`** (`+4.4 pp` over `flat_with_graph`).
- **Small & schema-sensitive models gain the most:** Strong models can ignore noise in a long prompt; small models drown in it. Focusing each branch on one short skill lifts `gemma-3-4b-it` **`4.25x` over `flat` (`10.0% -> 42.5%`)** and **`2.43x` over `flat_with_graph` (`17.5% -> 42.5%`)**.

### 2. Validation & Per-Node Contracts
- **100% node & edge contract coverage:** `make eval` runs `ruff`, 42 unit tests covering all `19/19` graph nodes and `7/7` edges, leak assertions (`assert_no_evicted_leak` ensures pruned skill text never enters prompt context), and an offline mock run.
- **3-arm statistical harness:** Compares `flat` (plain monolith), `flat_with_graph` (monolith + tactical graph), and `dag` (routed + pruned + tactical graph) on OpenRouter with `temperature=0.0`, Stockfish (`<= 30 cp` check), Wilson 95% CIs, and paired McNemar tests.

### 3. Reproducibility & Trace Backtesting
- Every dataset (`puzzle_set_sha256`) and skill file (`sha256`) is hash-pinned.
- Every step logs an immutable JSONL trace with the board, routed branches, proposals, and arbiter decision.
- Any single bad move can be replayed offline against an edited skill via `src/replay.py` without re-running the whole match ([`docs/DEBUGGING_A_LOST_GAME.md`](docs/DEBUGGING_A_LOST_GAME.md)).

---

## Results (`N=40` puzzles/model, `HEAD`, `seed=42`, OpenRouter, `--reasoning`, `max_tokens=4096`)

| Model | `flat` | `flat_with_graph` | `dag` | Tokens (`dag` vs graph) | Trace |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `openai/gpt-4.1-mini` | `13/40` (`32.5%`) | `22/40` (`55.0%`) | **`24/40` (`60.0%`)** | **`-52.2%` in** (`-50.6%` tot) | [json](traces/reason_40_gpt41_mini_3arm.json) |
| `anthropic/claude-haiku-4.5` | `11/40` (`27.5%`) | `19/40` (`47.5%`, `1` fail) | **`21/40` (`52.5%`, `0` fail)** | **`-50.5%` in** (`-21.8%` tot) | [json](traces/reason_40_haiku_45_3arm.json) |
| `deepseek/deepseek-chat` | `13/40` (`32.5%`) | **`22/40` (`55.0%`)** | `21/40` (`52.5%`) | **`-50.1%` in** (`-48.0%` tot) | [json](traces/reason_40_deepseek_chat_3arm.json) |
| `google/gemini-2.5-flash-lite` | `13/40` (`32.5%`, `4` fail) | `15/40` (`37.5%`, `4` fail) | **`20/40` (`50.0%`, `5` fail)** | **`-44.8%` in** (`+3.0%` tot) | [json](traces/reason_40_flash_lite_3arm.json) |
| `meta-llama/llama-3.3-70b-instruct` | `11/40` (`27.5%`) | `19/40` (`47.5%`) | **`20/40` (`50.0%`)** | **`-51.1%` in** (`-49.7%` tot) | [json](traces/reason_40_llama_70b_3arm.json) |
| `openai/gpt-4o-mini` | `12/40` (`30.0%`) | `19/40` (`47.5%`) | **`19/40` (`47.5%`, `SF30=19`)** | **`-51.6%` in** (`-49.3%` tot) | [json](traces/reason_40_gpt4o_mini_3arm.json) |
| `google/gemma-3-4b-it` | `4/40` (`10.0%`, `6` fail) | `7/40` (`17.5%`, `3` fail) | **`17/40` (`42.5%`, `3` fail)** | **`-44.1%` in** (`-41.8%` tot) | [json](traces/reason_40_gemma_4b_3arm.json) |
| `openai/gpt-4.1-nano` | `11/40` (`27.5%`) | **`19/40` (`47.5%`)** | `14/40` (`35.0%`) | **`-50.9%` in** (`-48.3%` tot) | [json](traces/reason_40_gpt41_nano_3arm.json) |
| `nvidia/nemotron-3.5-lightning` | `5/40` (`12.5%`, `35` fail) | `14/40` (`35.0%`, `26` fail) | **`14/40` (`35.0%`, `SF30=14`, `25` fail)** | `+3.4%` in (`+44.4%` tot) | [json](traces/reason_40_nemotron_lightning_3arm.json) |
| **8-Model Total** (excl. Nemotron, `N=320`/arm) | `88/320` (`27.5%`, `SF30=85`) | `142/320` (`44.4%`, `SF30=132`) | **`156/320` (`48.8%`, `SF30=143`)** | **`-49.3%` in** (`-34.3%` tot) | First 8 committed traces |
| **9-Model Total** (all `HEAD` runs, `N=360`/arm) | `93/360` (`25.8%`, `SF30=89`) | `156/360` (`43.3%`, `SF30=145`) | **`170/360` (`47.2%`, `SF30=157`)** | **`-35.2%` in** (`-6.8%` tot) | All 9 committed traces |

### Stronger Reasoning Models (`N=40`, same `seed=42` puzzles, Antigravity CLI)

Stronger thinking models solve far higher-Elo tactical puzzles (`82.5%–95.0%` vs `35.0%–60.0%` above) because deeper multi-ply reasoning handles the `26/40` positions beyond Python search—while DAG routing still cuts their chess prompt input by `-61.9%` to `-66.3%` (at `+12.4%` to `+28.8%` total tokens from per-branch thinking):

| Model | `flat` | `flat_with_graph` | `dag` | Tokens (`dag` vs graph) | Trace |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `agy:Gemini Neon (Medium)` | `36/40` (`90.0%`, `2` fail) | `34/40` (`85.0%`, `3` fail) | **`38/40` (`95.0%`, `SF30=35`, `1` fail)** | **`-66.3%` in** (`+28.8%` tot) | [json](traces/reason_40_agy_neon_3arm.json) |
| `agy:Gemini Hydrogen (Medium)` | `28/40` (`70.0%`, `1` fail) | **`34/40` (`85.0%`)** | `33/40` (`82.5%`, `SF30=30`) | **`-61.9%` in** (`+12.4%` tot) | [json](traces/reason_40_agy_hydrogen_3arm.json) |

*(Input tokens above measure chess prompt tokens via `_estimate_tokens`; `out` uses Antigravity CLI `output_tokens` including thinking.)*

On a **90-ply sequential benchmark** ([`data/past_games_sequences.json`](data/past_games_sequences.json), `google/gemini-3-flash-preview`, non-reasoning), `dag` scores `40/90` (`44.4%`, `SF30=68`) vs `flat` `37/90` (`41.1%`, `SF30=64`) using **`-53.1%` fewer input tokens** ([trace](traces/apple_wb90_3_flash_v5_dag_graph.json)).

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

Every model is evaluated on the same `HEAD` harness (`dag` arm, `N=40`), making it easy to pick the right cost/accuracy point and see *how* each model fails:

| Model | Exact / `SF30` | Format Fails | Blunders / Reas. | Endgame (`N=14`) | Middlegame (`N=26`) | Best Fit & Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `openai/gpt-4.1-mini` | `24/40` / `22` | `0` | `15` / `1` | `9/14` (`120` cp) | `15/26` (`484` cp) | Best overall accuracy & cost (`-50.6%` total tokens); `0` format errors |
| `anthropic/claude-haiku-4.5` | `21/40` / `19` | `0` | `18` / `1` | `5/14` (`405` cp) | `16/26` (`358` cp) | Strong middlegame; `dag` eliminates format drift (`0` fail) and cuts total tokens `-21.8%` |
| `deepseek/deepseek-chat` | `21/40` / `19` | `0` | `18` / `1` | `7/14` (`333` cp) | `14/26` (`526` cp) | High value (`-48.0%` total tokens); `1` puzzle behind `flat_with_graph` |
| `google/gemini-2.5-flash-lite` | `20/40` / `17` | `5` | `14` / `1` | `5/14` (`504` cp) | `15/26` (`404` cp) | Strong `+12.5 pp` lift over `flat_with_graph`; thinking tokens add `+3.0%` total |
| `meta-llama/llama-3.3-70b-instruct` | `20/40` / `18` | `0` | `19` / `1` | `6/14` (`319` cp) | `14/26` (`483` cp) | Best open-weights result (`50%`, `-49.7%` total tokens, `0` fail) |
| `openai/gpt-4o-mini` | `19/40` / `19` | `0` | `20` / `1` | `8/14` (`204` cp) | `11/26` (`675` cp) | Solid endgames (`8/14`), `-49.3%` total tokens |
| `google/gemma-3-4b-it` | `17/40` / `15` | `3` | `19` / `1` | `6/14` (`467` cp) | `11/26` (`1103` cp) | Needs `dag` (`4.25x` over `flat`, `2.43x` over `flat_with_graph`) |
| `openai/gpt-4.1-nano` | `14/40` / `14` | `0` | `25` / `1` | `6/14` (`245` cp) | `8/26` (`1165` cp) | Clean JSON, struggles on sharp middlegame tactics (`dag` trails `flat_with_graph`) |
| `nvidia/nemotron-3.5-lightning` | `14/40` / `14` | `25` | `1` / `0` | `4/14` (`1129` cp) | `11/26` (`1607` cp) | `25/40` still truncate inside `4096`-tok reasoning cap (`by_game_type` counts 1 lucky fallback) |

---

## Trade-Offs (What Doesn't Work for Free)

- **Thinking models spend more output tokens when `--reasoning` runs on every branch:** On `gemini-2.5-flash-lite` (`+3.0%` total) and `nemotron-3.5-lightning` (`+44.4%` total), parallel branches multiply internal thinking tokens. Even with `--reasoning` passed on the CLI, models that do not emit separate thinking tokens (`gpt-4.1-mini`, `deepseek-chat`, `llama-3.3-70b-instruct`, `gpt-4o-mini`, `gemma-3-4b-it`, `gpt-4.1-nano`) cut *total* tokens (`in + out`) by `-41.8%` to `-50.6%`.
- **API latency vs. local inference:** Over remote HTTP APIs, running 2–3 branches adds round-trip latency compared to a single `flat` call.
- **Scope limits:** `N=40` puzzles per model is a compact tactical benchmark, single-FEN puzzles don't test multi-ply handoffs (that's why the `N=90` sequential suite exists), and `google/gemini-3-flash-preview` was omitted from the `HEAD` `N=40` re-run after hitting OpenRouter's `402` credit limit.

---

## Summary & Recommendations

**Bottom line:** Across 8 standard models (`N=320`/arm), `dag` delivers the highest accuracy (**`48.8%`** vs `44.4%` `flat_with_graph` vs `27.5%` `flat`) while cutting **`-49.3%` input tokens** and **`-34.3%` total tokens**. Even including `nemotron-3.5-lightning` (`N=360`/arm), `dag` leads at **`47.2%`** (`-35.2%` input, `-6.8%` total).

**What to do in practice:**
1. **Compute options cheap, reason once on conflict:** Do not enable `--reasoning` on every parallel branch—run fast non-thinking models (`openai/gpt-4.1-mini`, `deepseek/deepseek-chat`, or `meta-llama/llama-3.3-70b-instruct`) to generate branch proposals and trigger reasoning **once** only when the arbiter flags a conflict (`--escalation-reasoning`).
2. **Short-circuit deterministic wins:** Skip LLM calls completely whenever Python tactical search (`build_combination_graph`) already found a forced win (`14/40` puzzles here, just like `opening_book`), reserving model calls for the remaining `26/40` positions where `dag` adds `+4.4 pp` over `flat_with_graph` at `-49.3%` input tokens.
3. **Mandatory for small or schema-strict models:** When deploying smaller models (`gemma-3-4b-it`: `10.0% -> 42.5%`) or models prone to JSON drift (`claude-haiku-4.5`: `0` format failures in `dag`), isolate one micro-skill per call instead of stuffing a monolith.
4. **Next benchmark:** Run a calibrated Stockfish `UCI_LimitStrength` Elo gauntlet ([`evals/elo_ratings.py`](evals/elo_ratings.py)) with reasoning-enabled escalation to measure Elo gains alongside puzzle accuracy.

---

## Quick Start

```bash
uv venv && uv pip install -e ".[dev]" && cp .env.example .env
make eval

# Live 3-arm run via OpenRouter
LLM_MOCK=0 LLM_BASE_URL=https://openrouter.ai/api/v1 LLM_MAX_TOKENS=4096 \
.venv/bin/python -m evals.open_vs_closed_eval \
  --puzzles data/lichess_100_puzzles.json --n 40 --seed 42 \
  --arms flat,flat_with_graph,dag --models openai/gpt-4.1-mini \
  --no-opening-book --reasoning --stockfish --out traces/reason_40_gpt41_mini_3arm.json

# Replay a single frozen ply with an edited skill
.venv/bin/python -m src.replay \
  --trace traces/match_dag_vs_ab3_20261219T221357Z.jsonl \
  --ply 46 --skill skills/tactics_forcing.SKILL.md --mock
```

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

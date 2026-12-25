# chess-skill-dag-benchmark

Benchmark comparing monolithic LLM skill prompts against deterministic routing and isolated micro-skill DAGs on chess puzzles and full games.

- **Accuracy:** Across 10 models (`N=400`/arm), `dag` scores **51.8%** vs **47.8%** `flat + graph`, **31.5%** `flat`, and **35.0%** `graph-only` (0 LLM calls).
- **Token cost:** `dag` cuts input tokens by **49.4%** and total tokens by **26.3%** vs `flat + graph`; across the 4 reasoning-capable models (`N=160`), `--escalation-reasoning` cuts total tokens by **58.7%**.
- **Reproduce:** Setup, CLI commands, and trace replay live in [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

## The Problem

Most agentic skill setups fail in one of two ways: they stuff every instruction into a single monolithic prompt, or they retrieve text chunks via semantic RAG and drop them into the same context window. Both break in two places:
- **At runtime:** one LLM context has to arbitrate competing rules at once—spending tokens on irrelevant instructions and causing format drift on smaller models.
- **In reproduction & debugging:** non-deterministic retrieval and tangled rules make it impossible to reproduce a run reliably, isolate which rule caused a miss, or backtest an edit against frozen traces without re-verifying the entire prompt.

## The Method

This repo benchmarks a **state-driven micro-skill DAG** on chess:

1. **Compute state in code (0 tokens):** Python extracts board features, tactical combinations, and legal move refutations deterministically before calling any LLM.
2. **Route & prune:** A deterministic router selects only 2–3 relevant micro-skills (≤50 lines each) and drops the other 8–9 so pruned rules never enter the prompt.
3. **Isolate & arbitrate:** Each active skill runs in its own stateless context frame (`FEN` + ≤240-char handoff, no accumulating chat log). A deterministic arbiter filters refuted lines and resolves the move, escalating to a single LLM call only on conflict.

Everything is contract-tested (19/19 nodes, 7/7 edges), `sha256`-pinned, and logged to immutable JSONL traces so any bad move can be replayed offline against an edited skill.

### Why Chess?

Open-ended text benchmarks let plausible prose hide broken routing. Chess gives every state a compact representation (`FEN`), natural phase boundaries (opening, middlegame, endgame), and an exact oracle (ground-truth move + Stockfish centipawn loss)—making routing regressions and token overhead measurable to the single ply.

## Architecture

```mermaid
flowchart TD
    IN["Start State: FEN + prev handoff (≤240 chars, no chat history)"]
    IN --> PY["Deterministic Python Prep (0 LLM tokens):<br/>features.py + tactical graph + router.py"]

    PY -->|"Pruned (8–9 of 11 skills)"| PRUNED["Excluded from prompt (0 tokens, 0 distraction)"]
    PY -->|"Active branch 1"| B1["LLM Call 1 (Isolated Frame):<br/>Skill A (≤50 lines) + Board/Tactics + Handoff"]
    PY -->|"Active branch 2"| B2["LLM Call 2 (Isolated Frame):<br/>Skill B (≤50 lines) + Board/Tactics + Handoff"]

    B1 -->|"move_1, plan, conf"| ARB["Arbiter (0 LLM tokens):<br/>filter refuted moves → consensus / priority rule"]
    B2 -->|"move_2, plan, conf"| ARB

    ARB -->|"Resolved (0 extra tokens)"| OUT["End Output:<br/>UCI move + sanitized handoff (≤240 chars) + JSONL trace"]
    ARB -->|"Conflict"| ESC["Single-pass Escalation (1 LLM call):<br/>resolve competing candidates"]
    ESC --> OUT
```

## Benchmark Results

**Setup:** 10 models on OpenRouter, `N=40` puzzles/model (`seed=42`, `--no-opening-book`, `max_tokens=4096` with `--reasoning` enabled on 9 models, and disabled on `nvidia/nemotron-3.5-lightning` at `max_tokens=1024` where branch reasoning caused 25/40 format failures). Verified with exact match and Stockfish (`SF30`: ≤30 cp). All token `%` deltas are relative to `flat + graph`.

**Arms compared:**
- **`graph-only` (0 LLM):** deterministic tactical search (`build_combination_graph`) alone; finds **14/40 (35.0%)** exact wins (`triggered=15/40`) with 0 LLM tokens.
- **`flat`:** all 11 domain skills in one monolithic prompt (1 LLM call/ply).
- **`flat + graph`:** same monolith + `build_combination_graph` facts in context (1 LLM call/ply).
- **`dag` (base):** routed + pruned micro-skills (2–3 parallel LLM calls/ply) + `build_combination_graph` + deterministic arbiter. `Arbiter` hard-filters `allows_mate` refutations from `refuted_forcing`, but does **not** auto-override LLM moves with `verified_wins` (both `flat + graph` and `dag` see the same graph facts in context).
- **`dag` (non-think + 1-pass escalation):** non-thinking branches + single-pass `--escalation-reasoning` only when the arbiter hits a conflict (tested on the 4 reasoning-capable models).

**Key takeaways:**
- **The largest jump comes from the deterministic `tactical graph`:** Adding `build_combination_graph` lifts cohort accuracy from `flat` (31.5%) to `flat + graph` (47.8%, **+16.3 pp**). Routing through `dag` adds another **+4.0 pp** to **51.8%** (207/400 vs 191/400; `SF30=190` vs `177`), winning or tying on 8/10 models while cutting input tokens by 49.4%.
- **Monolith noise hurts smaller models most:** Strong models filter irrelevant rules themselves, so their main `dag` gain is lower input token volume. Smaller models struggle with monoliths (e.g., `gemma-3-4b-it` improves with isolation, and `claude-haiku-4.5` drops to 0 format fails), though ultra-tiny `gpt-4.1-nano` still trails `flat + graph`.
- **Reasoning belongs on conflicts, not every branch:** Running `--reasoning` on every branch burns 2.3x–4.4x more tokens and can break formatting, whereas `--escalation-reasoning` preserves most of the accuracy gain at a fraction of the token cost.

### 1. Summary Accuracy (`N=40` puzzles/model)

| Model | `flat` | `flat + graph` | `dag` (base) | Delta vs `flat + graph` | Traces |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gemini-3-flash-preview` | 65.0% | 77.5% | **80.0%** | +2.5 pp | [3-arm](traces/reason_40_3_flash_3arm.json) |
| `gpt-4.1-mini` | 32.5% | 55.0% | **60.0%** | +5.0 pp | [3-arm](traces/reason_40_gpt41_mini_3arm.json) |
| `claude-haiku-4.5` | 27.5% | 47.5% | **52.5%** | +5.0 pp | [3-arm](traces/reason_40_haiku_45_3arm.json) |
| `deepseek-chat` | 32.5% | **55.0%** | 52.5% | -2.5 pp | [3-arm](traces/reason_40_deepseek_chat_3arm.json) |
| `gemini-2.5-flash-lite` | 32.5% | 37.5% | **50.0%** | +12.5 pp | [3-arm](traces/reason_40_flash_lite_3arm.json) |
| `llama-3.3-70b-instruct` | 27.5% | 47.5% | **50.0%** | +2.5 pp | [3-arm](traces/reason_40_llama_70b_3arm.json) |
| `gpt-4o-mini` | 30.0% | 47.5% | **47.5%** | 0.0 pp | [3-arm](traces/reason_40_gpt4o_mini_3arm.json) |
| `nemotron-3.5-lightning` | 30.0% | 45.0% | **47.5%** | +2.5 pp | [3-arm](traces/reason_40_nemotron_lightning_3arm.json) |
| `gemma-3-4b-it` | 10.0% | 17.5% | **42.5%** | +25.0 pp | [3-arm](traces/reason_40_gemma_4b_3arm.json) |
| `gpt-4.1-nano` | 27.5% | **47.5%** | 35.0% | -12.5 pp | [3-arm](traces/reason_40_gpt41_nano_3arm.json) |
| **Cohort (`N=400`)** *(graph-only (0 LLM): 35.0%)* | **31.5%** | **47.8%** | **51.8%** | **+4.0 pp** | All 10 traces |

### 2. Reasoning Policy (4 reasoning-capable models, `N=160`)

| Policy | Accuracy | Total tokens vs `flat + graph` | Notes |
| :--- | :---: | :---: | :--- |
| `flat + graph` | 51.9% (83/160) | baseline | Single monolithic call with graph facts in context |
| `dag` (reasoning on all branches) | **57.5%** (92/160) | -5.2% | Adds +22.6% total tokens on `gemini-3-flash-preview`; `nemotron-3.5-lightning` ran non-thinking (`max_tokens=1024`) due to 25/40 format fails under branch reasoning |
| `dag` (non-think + 1-pass escalation) | 55.6% (89/160) | **-58.7%** | -52.0% input tokens; matches `gemini-3-flash-preview` at 32/40 (-72.0% total tokens, 2m35s vs 43m46s) and eliminates `gemini-2.5-flash-lite` format fails (0 vs 5); `nemotron-3.5-lightning` hits 4/40 fails. Traces: [`3-flash`](traces/esc_reason_40_3_flash_dag.json) · [`haiku-4.5`](traces/esc_reason_40_haiku_45_dag.json) · [`flash-lite`](traces/esc_reason_40_flash_lite_dag.json) · [`nemotron`](traces/esc_reason_40_nemotron_dag.json) |

### 3. Sequential Check & Head-to-Head vs Stockfish `UCI_Elo=1350`

- **90-ply sequential game test** ([`data/past_games_sequences.json`](data/past_games_sequences.json), `google/gemini-3-flash-preview`, non-reasoning, where both `flat` and `dag` receive the same ≤240-char `handoff_in`): `dag` scores **40/90 (44.4%, `SF30=68`)** vs `flat` **37/90 (41.1%, `SF30=64`)** using **53.1% fewer input tokens** (48.3% fewer total tokens, winning 8 vs 5 on disagreements; [trace](traces/apple_wb90_3_flash_v5_dag_graph.json)).

2-game White+Black matches vs Stockfish `UCI_Elo=1350` (max 80 plies/game; full multi-tier Elo gauntlet in `evals/elo_ratings.py` remains open):

| Model | Score | Notes |
| :--- | :---: | :--- |
| `google/gemini-3-flash-preview` (`dag` + `1-pass esc`) | **1.0/2.0** | 2 draws, 0 losses; conflict escalation fired in Game 1 (21.8k vs 9.7k output tokens) |
| `openai/gpt-4.1-mini` (`dag`) | **0.5/2.0** | 1 draw, 1 loss (ply 63) |
| `nvidia/nemotron-3.5-lightning` (`dag` non-think) | **0.5/2.0** | 1 draw, 1 loss (ply 45) |
| `deepseek/deepseek-chat` (`dag`) | **0.0/2.0** | 2 losses (ply 42, ply 59) |
| `meta-llama/llama-3.3-70b-instruct` (`dag`) | **0.0/2.0** | 2 losses (ply 28, ply 41) |

<details>
<summary>Concrete Match & Puzzle Examples (`dag` vs `flat`)</summary>

In all four cases below, `dag` finds the ground-truth move while `flat` misses:
- **Sequential match — `past_dag_vs_ab3_18_46_ply27` (`gemini-3-flash-preview`, tactical middlegame):** `flat` picks `e6d5`; `dag` routes to `tactics_forcing` and finds `e6d7` via `consensus`.
- **Sequential match — `past_dag_vs_ab3_18_46_ply35` (`gemini-3-flash-preview`, tactical middlegame):** `flat` picks `c5b7`; `dag` branches disagree, and single-pass `escalation` resolves `c5a4`.
- **Endgame puzzle — `lichess_009wR` (`gpt-4.1-mini`):** `flat` plays `f2h2`; `dag` routes to `endgame_conversion` and plays `f2f1` via `consensus`.
- **Middlegame puzzle — `lichess_00Bul` (`gpt-4.1-mini`):** `flat` plays `e5f7`; `dag` routes to `middlegame_attack` and finds `e5c6` via `consensus`.

</details>

<details>
<summary>Model Error Profiles (`dag` base arm, `N=40`: Exact + Format Fails + Misses = 40)</summary>

| Model | Exact / `SF30` | Format Fails | Misses (blunder / reasonable) | Endgame (`N=14`, avg cp loss) | Middlegame (`N=26`, avg cp loss) | Best Fit & Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `gemini-3-flash-preview` | 32/40 / 30 | 0 | 8 (8 / 0) | 11/14 (92 cp) | 21/26 (132 cp) | Highest accuracy (80.0%, `SF30=30`); `--reasoning` on all branches adds +22.6% total tokens |
| `gpt-4.1-mini` | 24/40 / 22 | 0 | 16 (15 / 1) | 9/14 (120 cp) | 15/26 (484 cp) | Best overall cost-accuracy balance (-50.6% total tokens); 0 format errors |
| `claude-haiku-4.5` | 21/40 / 19 | 0 | 19 (18 / 1) | 5/14 (405 cp) | 16/26 (358 cp) | Strong middlegame; `dag` eliminates format drift (0 fail) and cuts total tokens -21.8% |
| `deepseek-chat` | 21/40 / 19 | 0 | 19 (18 / 1) | 7/14 (333 cp) | 14/26 (526 cp) | High value (-48.0% total tokens); 1 puzzle behind `flat + graph` |
| `gemini-2.5-flash-lite` | 20/40 / 17 | 5 | 15 (14 / 1) | 5/14 (504 cp) | 15/26 (404 cp) | 5 format fails under `--reasoning` (0 fails under `--escalation-reasoning`) |
| `llama-3.3-70b-instruct` | 20/40 / 18 | 0 | 20 (19 / 1) | 6/14 (319 cp) | 14/26 (483 cp) | Best open-weights accuracy (50.0%, -49.7% total tokens, 0 fail) |
| `gpt-4o-mini` | 19/40 / 19 | 0 | 21 (20 / 1) | 8/14 (204 cp) | 11/26 (674 cp) | Solid endgames (8/14), -49.3% total tokens |
| `nemotron-3.5-lightning` | 19/40 / 17 | 0 | 21 (20 / 1) | 9/14 (228 cp) | 10/26 (996 cp) | Non-thinking 1024-tok arm (0 fails; `1-pass esc` reasoning hits 4 fails) |
| `gemma-3-4b-it` | 17/40 / 15 | 3 | 20 (19 / 1) | 6/14 (467 cp) | 11/26 (1103 cp) | Large jump over `flat` (10.0% → 42.5%) and `flat + graph` (17.5%) |
| `gpt-4.1-nano` | 14/40 / 14 | 0 | 26 (25 / 1) | 6/14 (245 cp) | 8/26 (1165 cp) | Clean JSON, struggles on sharp middlegame tactics (`dag` trails `flat + graph`) |

</details>

## Limitations & Threats to Validity

- **Domain proxy:** Chess provides a deterministic tactical graph and exact engine oracle (`Stockfish`). In open-ended domains (code generation, SQL, customer support), gains from deterministic preprocessing often exceed gains from micro-skill splitting alone.
- **Statistical power & repeated-puzzle correlation:** `N=40` puzzles per model gives wide per-model confidence intervals. Moreover, the 207/400 vs 191/400 cohort difference (16 puzzles) comes from the same 40 puzzles evaluated across 10 models rather than 400 fully independent samples, so formal claims require **paired bootstrap / McNemar** tests over `(model, puzzle)` pairs with confidence intervals.
- **Compute parity:** Beyond token counts, `flat` and `flat + graph` make 1 LLM call per ply whereas `dag` makes 2–3 parallel calls (+ optional 1 escalation call). That affects end-to-end latency, API rate limits, duplicated output tokens, and dollar cost (and enabling `--reasoning` on every branch can raise total tokens, e.g. +22.6% on `gemini-3-flash-preview`).

### Next Ablations / Open Work

1. **`router-only`:** Select 1 micro-skill and make 1 LLM call per ply (no parallel branches or arbiter) to isolate context pruning from multi-branch ensembling.
2. **`graph-auto-override`:** Execute `verified_wins` directly without an LLM call, falling back to the LLM only when the tactical graph finds no forced win.
3. **Paired statistics:** Compute McNemar / paired bootstrap confidence intervals on the existing `traces/*.json` artifacts.

## Testing, Verified Nodes & How to Extend

Splitting a prompt only helps if you can trust each piece and change one skill without breaking the rest. Every run pins `puzzle_set_sha256` and `sha256` skill hashes, logs immutable JSONL traces, and lets you replay any single ply offline ([`docs/DEBUGGING_A_LOST_GAME.md`](docs/DEBUGGING_A_LOST_GAME.md)).

### Verified Nodes (19/19 nodes, 7/7 edges in [`tests/test_dag_nodes.py`](tests/test_dag_nodes.py))

`make eval` enforces contracts across all 19 graph nodes (8 deterministic/pipeline nodes + 11 `*.SKILL.md` micro-skills) and 7 core edges (42 tests total):
- **`opening_book` (0 tok):** Known book FENs return a legal move with 0 LLM calls (disabled via `--no-opening-book` in benchmarks).
- **`extract_features` & `router` (0 tok):** Deterministic board features + phase transitions select 2–3 skills and pin `sha256` hashes.
- **`patterns` (0 tok):** Tactical search emits `verified_wins` and `refuted_forcing` lines.
- **`frame_isolation` (0 tok):** Caps handoffs at ≤240 chars; `assert_no_evicted_leak` proves pruned skill text never enters prompt context.
- **`micro_skill` (x11, LLM):** Valid YAML frontmatter, ≤50 lines per file, strict JSON output with legal UCI move.
- **`arbiter` & `replay_trace` (0 tok):** Filters refuted lines, resolves consensus/escalation, and replays a frozen ply against an edited skill (`src/replay.py`, `find_first_divergence` in `src/trace.py`).

### Extending the Graph Safely

1. **Add a micro-skill:** Create `skills/<name>.SKILL.md` (≤50 lines, valid YAML `name` and `description`), then add its routing rule in `src/router.py`.
2. **Add a deterministic check:** Put zero-token detectors in `src/features.py` or `src/patterns.py` before reaching for more LLM text.
3. **Keep node contracts green:** Run `make eval` so `tests/test_dag_nodes.py` verifies 100% node/edge coverage and leak isolation for the new skill.
4. **Backtest before merging:** Replay failing plies from `traces/*.jsonl` with `src/replay.py` and run `evals/open_vs_closed_eval.py` over `N >= 30` cases to confirm the new node improves or matches the baseline.

## Reuse & Transfer Patterns

- **Core lesson:** Deterministic state + narrow context + escalation on conflict outperforms stuffing everything into one large prompt. The 90-ply sequential check and 2-game Stockfish matches verify handoff and pipeline stability, not a full playing-strength rating.
- **When `router + 1 LLM call` is enough:** If your workflow has mutually exclusive phases with no competing heuristics, deterministic routing into a single active skill avoids parallel-branch overhead while still isolating context.
- **When full `DAG + arbiter` pays off:** When multiple concerns overlap on the same step (e.g., endgame conversion + forcing tactics), parallel ≤50-line leaves with deterministic filtering and `--escalation-reasoning` only on conflict isolate failures and enable leaf-level `src/replay.py` backtesting without re-verifying the whole tree.
- **Template:** [`dag-skill-builder`](https://github.com/antoxar/dag-skill-builder) packages the `SKILL.md` sizing rules and `evals/node_eval_template.py` contract checks for other domains.

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

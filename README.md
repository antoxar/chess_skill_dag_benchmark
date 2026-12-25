# chess-skill-dag-benchmark

Benchmark comparing monolithic LLM skill prompts against deterministic routing and isolated micro-skill DAGs on chess puzzles and full games.

- **Accuracy:** Across 10 models (`N=400`/arm), `dag` scores **51.8%** vs **47.8%** `flat_with_graph`, **31.5%** `flat`, and **35.0%** `graph-only` (0 LLM calls)—reaching **80.0%** on `google/gemini-3-flash-preview` and **4.25x** over `flat` on `google/gemma-3-4b-it`.
- **Token cost:** `dag` cuts input tokens by **49.4%** and total tokens by **26.3%** relative to `flat_with_graph`. Keeping branches non-thinking and enabling **reasoning only on arbiter conflicts** (`--escalation-reasoning`) cuts thinking-model total tokens by **58.7%** (**72.0%** on `gemini-3-flash-preview`).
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

**Setup:** 10 models on OpenRouter, `N=40` puzzles/model (`seed=42`, `--no-opening-book`, `max_tokens=4096` with `--reasoning` enabled on 9 models—active on 3 thinking models, no-op on 6 non-thinking models—and explicitly disabled on `nvidia/nemotron-3.5-lightning` at `max_tokens=1024`, where branch reasoning caused 25/40 format failures). Verified with exact match and Stockfish (`SF30`: ≤30 cp). All token `%` deltas are relative to `flat_with_graph`.

**Arms compared:**
- **`graph-only` (0 LLM):** deterministic tactical search (`build_combination_graph`) alone; finds **14/40 (35.0%)** exact wins (`triggered=15/40`) with 0 LLM tokens.
- **`flat`:** all 11 domain skills in one monolithic prompt (1 LLM call/ply).
- **`flat_with_graph`:** same monolith + `build_combination_graph` facts in context (1 LLM call/ply).
- **`dag` (branch reas.):** routed + pruned micro-skills (2–3 parallel LLM calls/ply) + `build_combination_graph` + deterministic arbiter. `Arbiter` hard-filters `allows_mate` refutations from `refuted_forcing`, but does **not** auto-override LLM moves with `verified_wins` (both `flat_with_graph` and `dag` see the same graph facts in context).
- **`dag` (1-pass esc. reas.):** non-thinking branches + **single-pass `--escalation-reasoning`** only when the arbiter hits a conflict (tested on the 4 reasoning-capable models).

**Key takeaways:**
- **Code beats prompts on sharp tactics:** Python tactical search alone finds 14/40 forced wins (35.0%) before any LLM call. Adding it lifts the 10-model cohort from 31.5% (`flat`) to 47.8% (`flat_with_graph`), and routing through `dag` reaches **51.8%** (207/400, `SF30=190`, winning or tying on 8/10 models) with **49.4% fewer input** and **26.3% fewer total tokens**.
- **Weak models drown in monoliths; strong models save half their input:** Strong models filter monolith noise themselves (`gemini-3-flash-preview`: 77.5% → 80.0%), so their main `dag` win is ~50% lower input cost. Smaller models cannot filter monoliths—isolating one short skill lifts `gemma-3-4b-it` **4.25x over `flat`** (10.0% → 42.5%) and drops `claude-haiku-4.5` to 0 format fails (though ultra-tiny `gpt-4.1-nano` still trails `flat_with_graph`: 35.0% vs 47.5%).
- **Default policy—reasoning only on conflicts (or off):** Running `--reasoning` on every branch burns 2.3x–4.4x more tokens for little or no gain and can break formatting (`nemotron-3.5-lightning` hits 25/40 fails under `--reasoning` vs 0 fails in non-thinking mode). Using `--escalation-reasoning` across the 4 reasoning-capable models (`N=160`) keeps accuracy at **55.6%** (89/160 vs 51.9% `flat_with_graph`) while cutting total tokens by **58.7%** (and matching `gemini-3-flash-preview`'s 32/40 at **72.0% fewer total tokens** and 17x faster: 2m35s vs 43m46s).

| Model | `flat` | `flat_with_graph` | `dag` *(branch reas.)* | `dag` *(1-pass esc. reas.)* | Traces |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `gemini-3-flash-preview` | 26/40 (65.0%, 1 fail) | 31/40 (77.5%) | **32/40 (80.0%)** (-51.1% in, +22.6% tot) | **32/40 (80.0%)** (**-72.0% tot**) | [3-arm](traces/reason_40_3_flash_3arm.json) · [esc](traces/esc_reason_40_3_flash_dag.json) |
| `gpt-4.1-mini` | 13/40 (32.5%) | 22/40 (55.0%) | **24/40 (60.0%)** (-52.2% in, **-50.6% tot**) | — *(non-thinking)* | [3-arm](traces/reason_40_gpt41_mini_3arm.json) |
| `claude-haiku-4.5` | 11/40 (27.5%) | 19/40 (47.5%, 1 fail) | **21/40 (52.5%, 0 fail)** (-50.5% in, -21.8% tot) | **20/40 (50.0%, 0 fail)** (**-55.4% tot**) | [3-arm](traces/reason_40_haiku_45_3arm.json) · [esc](traces/esc_reason_40_haiku_45_dag.json) |
| `deepseek-chat` | 13/40 (32.5%) | **22/40 (55.0%)** | 21/40 (52.5%) (-50.1% in, **-48.0% tot**) | — *(non-thinking)* | [3-arm](traces/reason_40_deepseek_chat_3arm.json) |
| `gemini-2.5-flash-lite` | 13/40 (32.5%, 4 fail) | 15/40 (37.5%, 4 fail) | **20/40 (50.0%, 5 fail)** (-44.8% in, +3.0% tot) | **19/40 (47.5%, 0 fail)** (**-64.3% tot**) | [3-arm](traces/reason_40_flash_lite_3arm.json) · [esc](traces/esc_reason_40_flash_lite_dag.json) |
| `llama-3.3-70b-instruct` | 11/40 (27.5%) | 19/40 (47.5%) | **20/40 (50.0%)** (-51.1% in, **-49.7% tot**) | — *(non-thinking)* | [3-arm](traces/reason_40_llama_70b_3arm.json) |
| `gpt-4o-mini` | 12/40 (30.0%) | 19/40 (47.5%) | **19/40 (47.5%, SF30=19)** (-51.6% in, **-49.3% tot**) | — *(non-thinking)* | [3-arm](traces/reason_40_gpt4o_mini_3arm.json) |
| `nemotron-3.5-lightning`\* | 12/40 (30.0%) | 18/40 (45.0%) | **19/40 (47.5%, SF30=17)** (-48.8% in, **-45.1% tot**) | 18/40 (45.0%, 4 fail, -30.0% tot) | [3-arm](traces/reason_40_nemotron_lightning_3arm.json) · [esc](traces/esc_reason_40_nemotron_dag.json) |
| `gemma-3-4b-it` | 4/40 (10.0%, 6 fail) | 7/40 (17.5%, 3 fail) | **17/40 (42.5%, 3 fail)** (-44.1% in, **-41.8% tot**) | — *(non-thinking)* | [3-arm](traces/reason_40_gemma_4b_3arm.json) |
| `gpt-4.1-nano` | 11/40 (27.5%) | **19/40 (47.5%)** | 14/40 (35.0%) (-50.9% in, **-48.3% tot**) | — *(non-thinking)* | [3-arm](traces/reason_40_gpt41_nano_3arm.json) |
| **4 Reasoning-Capable Models**\** (`N=160`/arm) | 62/160 (38.8%) | 83/160 (51.9%) | **92/160 (57.5%)** (-5.2% tot) | **89/160 (55.6%)** (**-52.0% in, -58.7% tot**) | 4 models above |
| **10-Model Total** (`N=400`/arm) | 126/400 (31.5%, SF30=121) | 191/400 (47.8%, SF30=177) | **207/400 (51.8%, SF30=190)** (-49.4% in, -26.3% tot) | — *(see 4-model row above)* | All 10 traces |

*\*`nvidia/nemotron-3.5-lightning`'s 3-arm baseline ran in non-thinking mode (`max_tokens=1024`); `0-LLM` `graph-only` baseline scores 14/40 (35.0%) with 0 tokens.*

### Sequential & Full-Game Checks

- **90-ply sequential game test** ([`data/past_games_sequences.json`](data/past_games_sequences.json), `google/gemini-3-flash-preview`, non-reasoning, where both `flat` and `dag` receive the same ≤240-char `handoff_in`): `dag` scores **40/90 (44.4%, `SF30=68`)** vs `flat` **37/90 (41.1%, `SF30=64`)** using **53.1% fewer input tokens** (48.3% fewer total tokens, winning 8 vs 5 on disagreements; [trace](traces/apple_wb90_3_flash_v5_dag_graph.json)).
- **Head-to-Head vs Stockfish `UCI_Elo=1350`** (2-game White+Black, max 80 plies/game): `google/gemini-3-flash-preview` (`dag` + `1-pass esc`) scores **1.0/2.0** (2 draws, 0 losses; conflict escalation fired in Game 1 with 21.8k vs 9.7k output tokens), `openai/gpt-4.1-mini` (`dag`) scores **0.5/2.0** (draw + ply-63 loss), `nvidia/nemotron-3.5-lightning` (`dag` non-think) scores **0.5/2.0** (draw + ply-45 loss), `deepseek/deepseek-chat` (`dag`) scores **0.0/2.0** (ply-42 + ply-59 losses), and `meta-llama/llama-3.3-70b-instruct` (`dag`) scores **0.0/2.0** (ply-28 + ply-41 losses). Full multi-tier Elo gauntlet (`evals/elo_ratings.py`) remains open for larger sample sizes.

<details>
<summary>Concrete Match & Puzzle Examples (`dag` vs `flat`)</summary>

In all four cases below, `dag` finds the ground-truth move while `flat` misses:
- **Sequential match — `past_dag_vs_ab3_18_46_ply27` (`gemini-3-flash-preview`, tactical middlegame):** `flat` picks `e6d5`; `dag` routes to `tactics_forcing` and finds `e6d7` via `consensus`.
- **Sequential match — `past_dag_vs_ab3_18_46_ply35` (`gemini-3-flash-preview`, tactical middlegame):** `flat` picks `c5b7`; `dag` branches disagree, and single-pass `escalation` resolves `c5a4`.
- **Endgame puzzle — `lichess_009wR` (`gpt-4.1-mini`):** `flat` plays `f2h2`; `dag` routes to `endgame_conversion` and plays `f2f1` via `consensus`.
- **Middlegame puzzle — `lichess_00Bul` (`gpt-4.1-mini`):** `flat` plays `e5f7`; `dag` routes to `middlegame_attack` and finds `e5c6` via `consensus`.

</details>

<details>
<summary>Model Error Profiles (`dag` branch-reas. / base arm, `N=40`: Exact + Format Fails + Legal Blunders + Reasonable = 40)</summary>

| Model | Exact / `SF30` | Format Fails | Legal Blunders / Reasonable | Endgame (`N=14`, avg cp loss) | Middlegame (`N=26`, avg cp loss) | Best Fit & Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `gemini-3-flash-preview` | 32/40 / 30 | 0 | 8 / 0 | 11/14 (92 cp) | 21/26 (132 cp) | Highest accuracy (80.0%, `SF30=30`); `--reasoning` on all branches adds +22.6% total tokens |
| `gpt-4.1-mini` | 24/40 / 22 | 0 | 15 / 1 | 9/14 (120 cp) | 15/26 (484 cp) | Best overall cost-accuracy balance (-50.6% total tokens); 0 format errors |
| `claude-haiku-4.5` | 21/40 / 19 | 0 | 18 / 1 | 5/14 (405 cp) | 16/26 (358 cp) | Strong middlegame; `dag` eliminates format drift (0 fail) and cuts total tokens -21.8% |
| `deepseek-chat` | 21/40 / 19 | 0 | 18 / 1 | 7/14 (333 cp) | 14/26 (526 cp) | High value (-48.0% total tokens); 1 puzzle behind `flat_with_graph` |
| `gemini-2.5-flash-lite` | 20/40 / 17 | 5 | 14 / 1 | 5/14 (504 cp) | 15/26 (404 cp) | 5 format fails under `--reasoning` (0 fails under `--escalation-reasoning`) |
| `llama-3.3-70b-instruct` | 20/40 / 18 | 0 | 19 / 1 | 6/14 (319 cp) | 14/26 (483 cp) | Best open-weights accuracy (50.0%, -49.7% total tokens, 0 fail) |
| `gpt-4o-mini` | 19/40 / 19 | 0 | 20 / 1 | 8/14 (204 cp) | 11/26 (674 cp) | Solid endgames (8/14), -49.3% total tokens |
| `nemotron-3.5-lightning` | 19/40 / 17 | 0 | 20 / 1 | 9/14 (228 cp) | 10/26 (996 cp) | Non-thinking 1024-tok arm (0 fails; `1-pass esc` reasoning hits 4 fails) |
| `gemma-3-4b-it` | 17/40 / 15 | 3 | 19 / 1 | 6/14 (467 cp) | 11/26 (1103 cp) | Needs `dag` (4.25x over `flat`, 2.43x over `flat_with_graph`) |
| `gpt-4.1-nano` | 14/40 / 14 | 0 | 25 / 1 | 6/14 (245 cp) | 8/26 (1165 cp) | Clean JSON, struggles on sharp middlegame tactics (`dag` trails `flat_with_graph`) |

</details>

## Limitations & Threats to Validity

- **Domain proxy:** Chess provides a deterministic tactical graph and exact engine oracle (`Stockfish`). In open-ended domains (code generation, SQL, customer support), gains from deterministic preprocessing often exceed gains from micro-skill splitting alone.
- **Per-model sample size:** `N=40` puzzles per model gives wide per-model Wilson CIs; aggregate conclusions rest on the `N=400`/arm cohort (`N=160`/arm for thinking-mode comparisons).
- **Compute parity:** `flat` and `flat_with_graph` make 1 LLM call per ply, whereas `dag` makes 2–3 parallel branch calls (+ optional 1 escalation call). `dag` trades extra API calls for 49.4% fewer input tokens (26.3% total) and 58.7% fewer total tokens under `--escalation-reasoning`—whereas enabling `--reasoning` on every branch can increase total cost (+22.6% total tokens on `gemini-3-flash-preview`).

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

- **When `router + 1 LLM call` is enough:** If your workflow has mutually exclusive phases with no competing heuristics, deterministic routing into a single active skill avoids parallel-branch overhead while still isolating context.
- **When full `DAG + arbiter` pays off:** When multiple concerns overlap on the same step (e.g., endgame conversion + forcing tactics), parallel ≤50-line leaves with deterministic filtering and `--escalation-reasoning` only on conflict isolate failures and enable leaf-level `src/replay.py` backtesting without re-verifying the whole tree.
- **Template:** [`dag-skill-builder`](https://github.com/antoxar/dag-skill-builder) packages the `SKILL.md` sizing rules and `evals/node_eval_template.py` contract checks for other domains.

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

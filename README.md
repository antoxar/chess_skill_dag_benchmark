# chess-skill-dag-benchmark

Benchmark testing whether deterministic preprocessing, narrow skill routing, and conflict-only reasoning outperform stuffing all instructions into one monolithic prompt.

- **Main takeaway:** Deterministic code checks deliver the biggest accuracy jump (**+16.3 pp**); beyond that, execute code-verified answers directly, route strong models to a single short skill, and use a multi-branch DAG + arbiter for mid/small models.
- **Cost & reasoning:** Keeping branches non-thinking and enabling reasoning only on arbiter conflicts cuts total tokens by **53.3%** across the 10-model cohort (**58.7%** on reasoning-capable models).
- **Reproduce:** Setup, CLI commands, and trace replay live in [docs/QUICKSTART.md](docs/QUICKSTART.md).

## Architecture

```mermaid
flowchart TD
    IN["Start State: FEN + prev handoff (≤240 chars, no chat history)"]
    IN --> PY["Deterministic Python Prep (0 LLM tokens):<br/>features.py + tactical graph + router.py"]

    PY -->|"verified_wins (auto-override)"| OUT["End Output (0 LLM tokens on fast-path):<br/>UCI move + sanitized handoff (≤240 chars) + JSONL trace"]
    PY -->|"Pruned (8–9 of 11 skills)"| PRUNED["Excluded from prompt (0 tokens, 0 distraction)"]
    PY -->|"Active branch 1 (non-think)"| B1["LLM Call 1 (Isolated Frame):<br/>Skill A (≤50 lines) + Board/Tactics + Handoff"]
    PY -->|"Active branch 2 (non-think, DAG)"| B2["LLM Call 2 (Isolated Frame):<br/>Skill B (≤50 lines) + Board/Tactics + Handoff"]

    B1 -->|"move_1, plan, conf"| ARB["Arbiter (0 LLM tokens):<br/>filter refuted moves → consensus / priority rule"]
    B2 -->|"move_2, plan, conf"| ARB

    ARB -->|"Resolved (0 extra tokens)"| OUT
    ARB -->|"Conflict"| ESC["1-Pass Escalation (1 LLM call, optional reasoning):<br/>resolve competing candidates"]
    ESC --> OUT
```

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

## Benchmark Results

**Setup:** 10 models on OpenRouter, `N=40` puzzles/model (`seed=42`, `--no-opening-book`, `max_tokens=4096`). `--reasoning` was passed to 9 models (3 emitted reasoning tokens; 6 ignored it as non-thinking) and disabled on `nvidia/nemotron-3.5-lightning` at `max_tokens=1024` (where branch reasoning caused 25/40 format failures)—giving 10 models total: 4 reasoning-capable (with Nemotron tested in non-thinking mode for the 3-arm study run) and 6 non-thinking models. Verified with exact match and Stockfish (`SF30`: ≤30 cp). All token `%` deltas are relative to `flat + graph`.

**Arms compared:**
- **`graph-only` (0 LLM):** deterministic tactical search (`build_combination_graph`) alone; finds **14/40 (35.0%)** exact wins (`triggered=15/40`) with 0 LLM tokens.
- **`flat`:** all 11 domain skills in one monolithic prompt (1 LLM call/ply).
- **`flat + graph`:** same monolith + `build_combination_graph` facts in context (1 LLM call/ply).
- **`dag` (rec.):** recommended policy—routed + pruned micro-skills (2–3 non-thinking parallel calls/ply) + `build_combination_graph` + deterministic arbiter (hard-filters `allows_mate` from `refuted_forcing`, does **not** auto-override with `verified_wins`), with `--escalation-reasoning` on arbiter conflicts for reasoning-capable models.
- **`dag` (study):** 3-arm baseline where `--reasoning` was enabled on every parallel branch for the 3 thinking models (kept in code as an ablation study, not recommended).

**Key takeaways:**
- **Code catches the easy cases; LLMs do the real work:** Deterministic checks (`graph-only`) handle shallow tactics (`35.0%` on the mixed cohort), but drop to **`7.5%` (`3/40`)** on hard `1800–2500` multi-move puzzles. For hard problems, the LLM still drives the solution—the benchmark is about how **LLM context architecture** (`flat` vs `router_only` vs `dag`) affects accuracy and cost.
- **Context isolation beats monoliths even when code can't solve it:** Across the 10-model cohort, `dag (rec.)` reaches **51.0%** (`204/400`) vs `flat + graph` `47.8%` at **-53.3% total tokens**. On the hard `1800–2500` set (where `graph-only` is `7.5%`), **`router_only` (1 routed skill, 1 LLM call)** ties or beats both `flat + graph` and `dag` (`31.7%` vs `30.0%` and `28.3%`) at **-74.6% tokens**.
- **Small models gain the most from removing noise; reasoning belongs on conflicts:** Isolating context lifts `gemma-3-4b-it` by **+25.0 pp** on the main cohort (`17.5%` → `42.5%`, `p=0.0020`) and `+5.0 pp` on `1800–2500` (`15.0%` → `20.0%`). Enabling `--reasoning` on every branch (`dag (study)`) burns **+98.6% more output tokens** on the 4 reasoning models and breaks formatting; keeping branches non-thinking and escalating only on conflict saves **-58.7% total tokens**.

### 1. Summary Accuracy (`N=40` puzzles/model, recommended policy)

![Exact-Match Puzzle Accuracy](docs/accuracy_chart.svg)

| Model | `flat` | `flat + graph` | `dag` (rec.) | Delta vs `flat + graph` | Traces |
| :--- | :---: | :---: | :---: | :---: | :--- |
| gemini-3-flash-preview | 65.0% | 77.5% | **80.0%** | +2.5 pp | [3-arm](traces/reason_40_3_flash_3arm.json) · [esc](traces/esc_reason_40_3_flash_dag.json) |
| gpt-4.1-mini | 32.5% | 55.0% | **60.0%** | +5.0 pp | [3-arm](traces/reason_40_gpt41_mini_3arm.json) |
| claude-haiku-4.5 | 27.5% | 47.5% | **50.0%** | +2.5 pp | [3-arm](traces/reason_40_haiku_45_3arm.json) · [esc](traces/esc_reason_40_haiku_45_dag.json) |
| deepseek-chat | 32.5% | **55.0%** | 52.5% | -2.5 pp | [3-arm](traces/reason_40_deepseek_chat_3arm.json) |
| gemini-2.5-flash-lite | 32.5% | 37.5% | **47.5%** | +10.0 pp | [3-arm](traces/reason_40_flash_lite_3arm.json) · [esc](traces/esc_reason_40_flash_lite_dag.json) |
| llama-3.3-70b-instruct | 27.5% | 47.5% | **50.0%** | +2.5 pp | [3-arm](traces/reason_40_llama_70b_3arm.json) |
| gpt-4o-mini | 30.0% | 47.5% | **47.5%** | 0.0 pp | [3-arm](traces/reason_40_gpt4o_mini_3arm.json) |
| nemotron-3.5-lightning | 30.0% | 45.0% | **45.0%** | 0.0 pp | [3-arm](traces/reason_40_nemotron_lightning_3arm.json) · [esc](traces/esc_reason_40_nemotron_dag.json) |
| gemma-3-4b-it | 10.0% | 17.5% | **42.5%** | +25.0 pp | [3-arm](traces/reason_40_gemma_4b_3arm.json) |
| gpt-4.1-nano | 27.5% | **47.5%** | 35.0% | -12.5 pp | [3-arm](traces/reason_40_gpt41_nano_3arm.json) |
| **Cohort (`N=400`)** *(graph-only (0 LLM): 35.0%)* | **31.5%** | **47.8%** | **51.0%** | **+3.2 pp** | All 10 traces |

### 2. Reasoning Policy Study (4 reasoning-capable models, `N=160`)

| Policy | Accuracy | Total tokens vs `flat + graph` | Notes |
| :--- | :---: | :---: | :--- |
| `flat + graph` | 51.9% (83/160) | baseline | Single monolithic call with graph facts in context |
| `dag` (non-think + 1-pass escalation, **recommended**) | 55.6% (89/160) | **-58.7%** | -52.0% input, **-74.7% output**; matches `gemini-3-flash-preview` at 32/40 (-72.0% total tokens, 2m35s vs 43m46s) and eliminates `gemini-2.5-flash-lite` format fails (0 vs 5) |
| `dag` (study: reasoning on all branches, **anti-pattern**) | **57.5%** (92/160) | -5.2% | **Not recommended** (`51.8%` / `207/400` across all 10 models): burns **+98.6% more output tokens** (`276.9k` → `549.8k`), and `nemotron-3.5-lightning` hits 25/40 format fails under branch reasoning |

### 3. `router_only` & `graph_auto_override` Ablation (3 models, `N=40`, `seed=42`)

Exploratory live comparison on 3 representative models isolating **single-branch routing** (`router_only`: 1 skill, 1 LLM call) and **deterministic win execution** (`graph_auto_override`: 0 LLM tokens on `verified_wins`, `dag` fallback otherwise):

| Model | `flat + graph` | `router_only` (1 call) | `dag` (rec.) | `graph_auto_override` | Traces |
| :--- | :---: | :---: | :---: | :---: | :--- |
| gemini-3-flash-preview | 77.5% | **82.5%** (-87.0% tot) | 80.0% (-72.0% tot) | 80.0% (-84.0% tot) | [ablation](traces/ablation_40_3_flash.json) |
| gpt-4.1-mini | 55.0% | 45.0% (-76.1% tot) | **60.0%** (-50.6% tot) | **60.0%** (-70.6% tot) | [ablation](traces/ablation_40_gpt41_mini.json) |
| gemma-3-4b-it | 17.5% | 25.0% (-72.5% tot) | 42.5% (-41.8% tot) | **47.5%** (-67.8% tot) | [ablation](traces/ablation_40_gemma_4b.json) |

- **Model-tier hypothesis (pending 10-model / multi-seed validation):** On `gemini-3-flash-preview`, `router_only` (`33/40`, `82.5%`) is within 1 puzzle of `dag` (`32/40`, `80.0%`) at **-87.0% total tokens**, suggesting strong models may only need 1 routed skill. Conversely, `gpt-4.1-mini` (`45.0%` → `60.0%`) and `gemma-3-4b-it` (`25.0%` → `42.5%`) drop sharply without parallel branches + arbiter.
- **Code-first hierarchy (`graph_auto_override`):** Executing `verified_wins` directly matches or beats `dag` on all 3 models (lifting `gemma-3-4b-it` to **47.5%**) at **-67.8% to -84.0% fewer total tokens** than `flat + graph`.

### 4. Held-Out Hard Set (`1800–2500`, `N=40`, `graph-only = 7.5%`)

To test out-of-sample generalization without `mateIn1` or heuristic tuning, we fetched 40 fresh held-out puzzles rated `1811–2489` (avg `2163`, `data/lichess_hard_1800_2500.json`). Here `graph-only` (`0` LLM) drops from `35.0%` to **`7.5%` (`3/40`)**:

| Model | `flat` | `flat + graph` | `router_only` (1 call) | `dag` (rec.) | Traces |
| :--- | :---: | :---: | :---: | :---: | :--- |
| gemini-3-flash-preview | 42.5% | **52.5%** | **52.5%** (-75.9% tot) | 45.0% (-46.3% tot) | [3-flash](traces/hard_1800_2500_3_flash.json) |
| gpt-4.1-mini | 20.0% | **22.5%** | **22.5%** (-76.4% tot) | **22.5%** (-52.4% tot) | [gpt41-mini](traces/hard_1800_2500_gpt41_mini.json) |
| gemma-3-4b-it | 12.5% | 15.0% | **20.0%** (-71.6% tot) | 17.5% (-41.2% tot) | [gemma-4b](traces/hard_1800_2500_gemma_4b.json) |
| **3-Model Total (`N=120`)** | **25.0%** | **30.0%** | **31.7%** (**-74.6% tot**) | **28.3%** (-46.6% tot) | 3 traces |

- **Key LLM takeaway:** Deterministic code only handles the simplest `7.5%` here; on the remaining `92.5%` where the LLM must actually calculate, **`router_only` (1 routed skill, 1 LLM call)** gives the LLM the cleanest context—matching or beating both `flat + graph` and multi-branch `dag` (`38/120` vs `36/120` and `34/120`) at **-74.6% tokens**.

### 5. Sequential Check & Head-to-Head vs Stockfish `UCI_Elo=1350`

- **90-ply sequential game test** ([data/past_games_sequences.json](data/past_games_sequences.json), `google/gemini-3-flash-preview`, non-reasoning, where both `flat` and `dag` receive the same ≤240-char `handoff_in`): `dag` scores **40/90 (44.4%, `SF30=68`)** vs `flat` **37/90 (41.1%, `SF30=64`)** using **53.1% fewer input tokens** (48.3% fewer total tokens, winning 8 vs 5 on disagreements; [trace](traces/apple_wb90_3_flash_v5_dag_graph.json)).

2-game White+Black matches vs Stockfish `UCI_Elo=1350` (max 80 plies/game):

| Model | Score | Notes |
| :--- | :---: | :--- |
| google/gemini-3-flash-preview (`dag` + `1-pass esc`) | **1.0/2.0** | 2 draws, 0 losses; conflict escalation fired in Game 1 (21.8k vs 9.7k output tokens) |
| openai/gpt-4.1-mini (`dag`) | **0.5/2.0** | 1 draw, 1 loss (ply 63) |
| nvidia/nemotron-3.5-lightning (`dag` non-think) | **0.5/2.0** | 1 draw, 1 loss (ply 45) |
| deepseek/deepseek-chat (`dag`) | **0.0/2.0** | 2 losses (ply 42, ply 59) |
| meta-llama/llama-3.3-70b-instruct (`dag`) | **0.0/2.0** | 2 losses (ply 28, ply 41) |

Multi-tier Stockfish `UCI_LimitStrength` Elo checks (`evals/elo_ratings.py`; `Neon`, `Hydrogen`, and `Carbon` batches adjudicated at 40 plies, Stockfish depth-10 `+/-250 cp`):

| Model (`dag`) | Opponents (`UCI_Elo`) | Score | Elo (95% CI) |
| :--- | :--- | :---: | :--- |
| Gemini Carbon (Medium) | 4 games vs SF 2200 | 37.5% (1.5/4) | **2107 Elo** (1855..2196) |
| Gemini Neon (Medium) | 8 games vs SF 1320 / 1800 | 75.0% (6.0/8) | **1832 Elo** (1637..2454) |
| Gemini Hydrogen (Medium) | 8 games vs SF 1320 / 1800 | 68.8% (5.5/8) | **1761 Elo** (1572..2095) |
| google/gemini-3-flash-preview | 24 games vs SF 1320..2000 | 12.5% (3-0-21) | **1189 Elo** (336..1409) |

<details>
<summary>Concrete Match & Puzzle Examples (`dag` vs `flat`)</summary>

In all four cases below, `dag` finds the ground-truth move while `flat` misses:
- **Sequential match — `past_dag_vs_ab3_18_46_ply27` (`gemini-3-flash-preview`, tactical middlegame):** `flat` picks `e6d5`; `dag` routes to `tactics_forcing` and finds `e6d7` via `consensus`.
- **Sequential match — `past_dag_vs_ab3_18_46_ply35` (`gemini-3-flash-preview`, tactical middlegame):** `flat` picks `c5b7`; `dag` branches disagree, and single-pass `escalation` resolves `c5a4`.
- **Endgame puzzle — `lichess_009wR` (`gpt-4.1-mini`):** `flat` plays `f2h2`; `dag` routes to `endgame_conversion` and plays `f2f1` via `consensus`.
- **Middlegame puzzle — `lichess_00Bul` (`gpt-4.1-mini`):** `flat` plays `e5f7`; `dag` routes to `middlegame_attack` and finds `e5c6` via `consensus`.

</details>

<details>
<summary>Model Error Profiles (`N=40`, 3-arm `dag (study)` run)</summary>

*Note: This breakdown is from the 3-arm `dag (study)` run (where `gemini-2.5-flash-lite`'s 5 format fails occurred under branch reasoning; under `--escalation-reasoning` it has 0 format fails).*

| Model | Exact / `SF30` | Format Fails | Misses (blunder / reasonable) | Endgame (`N=14`, avg cp loss) | Middlegame (`N=26`, avg cp loss) | Best Fit & Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| gemini-3-flash-preview | 32/40 / 30 | 0 | 8 (8 / 0) | 11/14 (92 cp) | 21/26 (132 cp) | Highest accuracy (80.0%, `SF30=30`); `--reasoning` on all branches adds +22.6% total tokens |
| gpt-4.1-mini | 24/40 / 22 | 0 | 16 (15 / 1) | 9/14 (120 cp) | 15/26 (484 cp) | Best overall cost-accuracy balance (-50.6% total tokens); 0 format errors |
| claude-haiku-4.5 | 21/40 / 19 | 0 | 19 (18 / 1) | 5/14 (405 cp) | 16/26 (358 cp) | Strong middlegame; `dag` eliminates format drift (0 fail) and cuts total tokens -21.8% |
| deepseek-chat | 21/40 / 19 | 0 | 19 (18 / 1) | 7/14 (333 cp) | 14/26 (526 cp) | High value (-48.0% total tokens); 1 puzzle behind `flat + graph` |
| gemini-2.5-flash-lite | 20/40 / 17 | 5 | 15 (14 / 1) | 5/14 (504 cp) | 15/26 (404 cp) | 5 format fails under `--reasoning` (0 fails under `--escalation-reasoning`) |
| llama-3.3-70b-instruct | 20/40 / 18 | 0 | 20 (19 / 1) | 6/14 (319 cp) | 14/26 (483 cp) | Best open-weights accuracy (50.0%, -49.7% total tokens, 0 fail) |
| gpt-4o-mini | 19/40 / 19 | 0 | 21 (20 / 1) | 8/14 (204 cp) | 11/26 (674 cp) | Solid endgames (8/14), -49.3% total tokens |
| nemotron-3.5-lightning | 19/40 / 17 | 0 | 21 (20 / 1) | 9/14 (228 cp) | 10/26 (996 cp) | Non-thinking 1024-tok arm (0 fails; `1-pass esc` reasoning hits 4 fails) |
| gemma-3-4b-it | 17/40 / 15 | 3 | 20 (19 / 1) | 6/14 (467 cp) | 11/26 (1103 cp) | Large jump over `flat` (10.0% → 42.5%) and `flat + graph` (17.5%) |
| gpt-4.1-nano | 14/40 / 14 | 0 | 26 (25 / 1) | 6/14 (245 cp) | 8/26 (1165 cp) | Clean JSON, struggles on sharp middlegame tactics (`dag` trails `flat + graph`) |

</details>

## Limitations & Threats to Validity

- **Domain proxy & Python heuristic tuning:** Chess has a deterministic tactical graph and exact engine oracle (`Stockfish`). Moreover, `graph-only` solves `35.0%` (`14/40`) on the main cohort vs **`7.5%` (`3/40`)** on the held-out `1800–2500` set—showing that the `+16.3 pp` Python jump depends heavily on puzzle difficulty and shallow `mateIn1`/tactical coverage.
- **Statistical power (`N=40`/model):** On the `51.8%` (`207/400`) `dag (study)` cohort (`evals/paired_stats.py`), `dag` vs `flat + graph` has `37` vs `21` discordant pairs (exact McNemar `p=0.0479`, 95% CI `[+0.25, +7.50] pp`), but the same 40 puzzles repeat across all 10 models and removing `gemma-3-4b-it` (`10` vs `0`, `p=0.0020`) leaves `27` vs `21` (`p=0.4709`). Paired stats for the `51.0%` (`204/400`) `dag (rec.)` cohort are uncomputed because `esc_reason_40_*_dag.json` saved only aggregate arm metrics.
- **Compute parity & reasoning confounding:** `dag` makes 2–3 parallel calls (+ optional escalation) vs 1 call for `flat`; `avg_calls_per_ply`, `escalation_rate`, and USD cost were not aggregated in `reason_40_*` JSONs (beyond `2m35s` vs `43m46s` on `gemini-3-flash-preview`). Under `dag (rec.)`, `-53.3%` total tokens mixes DAG pruning with disabling branch reasoning; on the 7 non-thinking 3-arm runs alone, `dag` cuts total tokens by `-47.4%` (`-49.7%` in, `+42.8%` out: `26.9k` → `38.4k`). Output bloat (`+94.0%` across `N=400`; `+98.6%` across `N=160`) occurs only with `--reasoning` on every branch.

### Next Open Work

1. **Held-out validation & full 10-model ablation:** Run `router_only`, `graph_auto_override`, and `flat + graph (non-thinking)` across all 10 models on new seeds / held-out puzzles to separate architecture savings from reasoning policy and check Python generalization.
2. **Cluster-bootstrap & multi-tier Elo:** Archive per-puzzle JSONL records for puzzle-level cluster-bootstrap, and run `evals/elo_ratings.py` across multiple Stockfish Elo tiers if playing strength is a goal.

## Verification & Extending the Graph

Every run pins the puzzle set and skill file hashes (`sha256`), logs immutable JSONL traces, and lets you replay any single move offline against an edited skill ([docs/DEBUGGING_A_LOST_GAME.md](docs/DEBUGGING_A_LOST_GAME.md)).

- **Contract tests (`make eval`):** Verifies all 19 graph nodes and 7 core edges in [tests/test_dag_nodes.py](tests/test_dag_nodes.py) (`46` tests total)—ensuring skills stay under 50 lines, pruned skills never leak into active prompts, and every branch returns valid JSON with a legal move.
- **How to extend safely:**
  1. Put zero-token deterministic checks in `src/features.py` or `src/patterns.py` before adding more prompt text.
  2. Add new micro-skills as `skills/<name>.SKILL.md` (≤50 lines) and register their routing rule in `src/router.py`.
  3. Run `make eval` to keep node/edge contracts green, then replay failing traces with `src/replay.py` and verify on `N >= 30` cases via `evals/open_vs_closed_eval.py`.

## Reuse & Transfer Patterns

In plain English, the benchmark points to a simple hierarchy for building skills in other domains:

| Situation / Model Tier | Recommended Pattern | Why |
| :--- | :--- | :--- |
| **Deterministic check finds a verified fix/answer** | `auto-override` (`0` LLM tokens) | Execute what code checks already proved (**-67.8% to -84.0%** tokens) instead of asking an LLM to re-discover it. |
| **Frontier / strong models** (`gemini-3-flash` class) | `router_only` (1 routed skill, 1 call) | Hypothesis (`N=40`): matches or beats `dag` on both cohorts (`82.5%` vs `80.0%`; `52.5%` vs `45.0%` on `1800–2500`) at **-76% to -87% tokens**. |
| **Mid / small models** (`gpt-4.1-mini`, `gemma-3-4b` class) | `router_only` vs `DAG + arbiter` | `DAG + arbiter` leads on the main cohort (`60.0%` vs `45.0%`; `42.5%` vs `25.0%`), while `router_only` ties/leads on `1800–2500` — test both on `N >= 30`. |
| **Reasoning-capable models on conflicts** | `--escalation-reasoning` (conflict only) | Never enable thinking on every branch (**+98.6% output** bloat, format drift); escalate with thinking only when branches disagree (**-58.7% total tokens**). |
| **Ultra-tiny models** (`gpt-4.1-nano` class) | Test `flat + deterministic facts` vs `dag` | Gate on `N >= 30` paired cases; if `dag` trails, keep `flat + deterministic facts`. |

*(Transfer to SRE log triage, code review, SQL/schema checks, or local NPU models is a hypothesis not directly benchmarked here: write skills like code, verify deterministic checks first, keep branches non-thinking, and validate against a non-thinking monolith on `N >= 30` cases.)*
- **Template:** [dag-skill-builder](https://github.com/antoxar/dag-skill-builder) packages these `SKILL.md` sizing rules, model-tier routing conditions, escalation-only reasoning policy, and `evals/node_eval_template.py` contract checks.

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

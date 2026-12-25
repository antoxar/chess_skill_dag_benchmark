# chess-skill-dag-benchmark

Benchmark testing whether deterministic preprocessing, narrow skill routing, and conflict-only reasoning outperform stuffing all instructions into one monolithic prompt.

- **Main takeaway:** Deterministic code checks deliver the biggest accuracy jump (**+16.3 pp**); beyond that, execute code-verified answers directly, route strong models to a single short skill, and use a multi-branch DAG + arbiter for mid/small models.
- **Cost & reasoning:** Keeping branches non-thinking and enabling reasoning only on arbiter conflicts cuts total tokens by **53.3%** across the 10-model cohort (**58.7%** on reasoning-capable models).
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

**Setup:** 10 models on OpenRouter, `N=40` puzzles/model (`seed=42`, `--no-opening-book`, `max_tokens=4096`). `--reasoning` was passed to 9 models (3 emitted reasoning tokens and 6 ignored it as non-thinking), and explicitly disabled on `nvidia/nemotron-3.5-lightning` at `max_tokens=1024` (where branch reasoning caused 25/40 format failures)—giving 4 reasoning-capable models and 6 non-thinking models (7 non-thinking 3-arm runs total). Verified with exact match and Stockfish (`SF30`: ≤30 cp). All token `%` deltas are relative to `flat + graph`.

**Arms compared:**
- **`graph-only` (0 LLM):** deterministic tactical search (`build_combination_graph`) alone; finds **14/40 (35.0%)** exact wins (`triggered=15/40`) with 0 LLM tokens.
- **`flat`:** all 11 domain skills in one monolithic prompt (1 LLM call/ply).
- **`flat + graph`:** same monolith + `build_combination_graph` facts in context (1 LLM call/ply).
- **`dag` (base):** routed + pruned micro-skills (2–3 parallel LLM calls/ply) + `build_combination_graph` + deterministic arbiter. `Arbiter` hard-filters `allows_mate` refutations from `refuted_forcing`, but does **not** auto-override LLM moves with `verified_wins` (both `flat + graph` and `dag` see the same graph facts in context).
- **`dag` (non-think + 1-pass escalation):** non-thinking branches + single-pass `--escalation-reasoning` only when the arbiter hits a conflict (tested on the 4 reasoning-capable models).

**Key takeaways:**
- **Core finding — hierarchy of code, routing, and model tier:** The deterministic `tactical graph` drives the largest jump (`flat` 31.5% → `flat + graph` 47.8%, **+16.3 pp**). Beyond that, the right LLM topology depends on model tier and code capability: execute code-verified wins directly (`graph_auto_override`), give strong models a single routed skill (`router_only`, hypothesis on `N=40`), and use multi-branch `dag` + arbiter where mid/small models need multi-branch support.
- **Recommended policy (`51.0%`, `204/400`) vs study cohort (`51.8%`, `207/400`):** Across `N=400`, the recommended policy (`non-think` branches + `--escalation-reasoning` on conflicts) scores **51.0%** vs `flat + graph` **47.8%** and cuts total tokens by **-53.3%** (note: `-53.3%` combines DAG pruning and turning off branch reasoning; on the 7 non-thinking 3-arm runs alone, DAG cuts total tokens by **-47.4%**). Paired McNemar (`p=0.0479`, 95% CI `[+0.25, +7.50] pp`; `p=0.4709` excluding `gemma-3-4b-it`) is computed on the `51.8%` (`207/400`) study cohort; paired stats for the `51.0%` policy are not yet computed because `esc_reason_40_*_dag.json` stored only aggregate arm metrics without per-puzzle outcomes.
- **Reasoning belongs on conflicts, not every branch:** Running `--reasoning` on every parallel branch (kept in code only as an ablation study) burns **+98.6% more output tokens** on the 4 reasoning-capable models (`N=160`, `276.9k` → `549.8k`) for only +1.9 pp over `--escalation-reasoning` (57.5% vs 55.6%) and can break formatting (`nemotron-3.5-lightning` hits 25/40 format fails). Using non-thinking branches + `--escalation-reasoning` cuts output tokens by **74.7%** and total tokens by **58.7%** on those 4 models.

### 1. Summary Accuracy (`N=40` puzzles/model, recommended policy)

*For the 4 reasoning-capable models (`gemini-3-flash-preview`, `claude-haiku-4.5`, `gemini-2.5-flash-lite`, `nemotron-3.5-lightning`), `dag` below uses the recommended `non-think + 1-pass escalation` policy. Cohort `dag` with branch reasoning on all branches (study arm) is `51.8%` (`207/400`, exact McNemar `p=0.0479`, 95% CI `[+0.25, +7.50] pp`; `p=0.4709` excluding `gemma-3-4b-it`).*

| Model | `flat` | `flat + graph` | `dag` (rec.) | Delta vs `flat + graph` | Traces |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gemini-3-flash-preview` | 65.0% | 77.5% | **80.0%** | +2.5 pp | [3-arm](traces/reason_40_3_flash_3arm.json) · [esc](traces/esc_reason_40_3_flash_dag.json) |
| `gpt-4.1-mini` | 32.5% | 55.0% | **60.0%** | +5.0 pp | [3-arm](traces/reason_40_gpt41_mini_3arm.json) |
| `claude-haiku-4.5` | 27.5% | 47.5% | **50.0%** | +2.5 pp | [3-arm](traces/reason_40_haiku_45_3arm.json) · [esc](traces/esc_reason_40_haiku_45_dag.json) |
| `deepseek-chat` | 32.5% | **55.0%** | 52.5% | -2.5 pp | [3-arm](traces/reason_40_deepseek_chat_3arm.json) |
| `gemini-2.5-flash-lite` | 32.5% | 37.5% | **47.5%** | +10.0 pp | [3-arm](traces/reason_40_flash_lite_3arm.json) · [esc](traces/esc_reason_40_flash_lite_dag.json) |
| `llama-3.3-70b-instruct` | 27.5% | 47.5% | **50.0%** | +2.5 pp | [3-arm](traces/reason_40_llama_70b_3arm.json) |
| `gpt-4o-mini` | 30.0% | 47.5% | **47.5%** | 0.0 pp | [3-arm](traces/reason_40_gpt4o_mini_3arm.json) |
| `nemotron-3.5-lightning` | 30.0% | 45.0% | **45.0%** | 0.0 pp | [3-arm](traces/reason_40_nemotron_lightning_3arm.json) · [esc](traces/esc_reason_40_nemotron_dag.json) |
| `gemma-3-4b-it` | 10.0% | 17.5% | **42.5%** | +25.0 pp | [3-arm](traces/reason_40_gemma_4b_3arm.json) |
| `gpt-4.1-nano` | 27.5% | **47.5%** | 35.0% | -12.5 pp | [3-arm](traces/reason_40_gpt41_nano_3arm.json) |
| **Cohort (`N=400`)** *(graph-only (0 LLM): 35.0%)* | **31.5%** | **47.8%** | **51.0%** | **+3.2 pp** | All 10 traces |

### 2. Reasoning Policy Study (4 reasoning-capable models, `N=160`)

| Policy | Accuracy | Total tokens vs `flat + graph` | Notes |
| :--- | :---: | :---: | :--- |
| `flat + graph` | 51.9% (83/160) | baseline | Single monolithic call with graph facts in context |
| `dag` (non-think + 1-pass escalation, **recommended**) | 55.6% (89/160) | **-58.7%** | -52.0% input, **-74.7% output**; matches `gemini-3-flash-preview` at 32/40 (-72.0% total tokens, 2m35s vs 43m46s) and eliminates `gemini-2.5-flash-lite` format fails (0 vs 5) |
| `dag` (reasoning on all branches, **anti-pattern study**) | **57.5%** (92/160) | -5.2% | **Not recommended** (kept in code as study only): burns **+98.6% more output tokens** (`+22.6%` total on `gemini-3-flash-preview`), and `nemotron-3.5-lightning` hits 25/40 format fails under branch reasoning |

### 3. `router_only` & `graph_auto_override` Ablation (3 models, `N=40`, `seed=42`)

Exploratory live comparison on 3 representative models isolating **single-branch routing** (`router_only`: 1 skill, 1 LLM call) and **deterministic win execution** (`graph_auto_override`: 0 LLM tokens on `verified_wins`, `dag` fallback otherwise):

| Model | `flat + graph` | `router_only` (1 call) | `dag` (rec.) | `graph_auto_override` | Traces |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gemini-3-flash-preview` | 77.5% | **82.5%** (-87.0% tot) | 80.0% (-72.0% tot) | 80.0% (-84.0% tot) | [ablation](traces/ablation_40_3_flash.json) |
| `gpt-4.1-mini` | 55.0% | 45.0% (-76.1% tot) | **60.0%** (-50.6% tot) | **60.0%** (-70.6% tot) | [ablation](traces/ablation_40_gpt41_mini.json) |
| `gemma-3-4b-it` | 17.5% | 25.0% (-72.5% tot) | 42.5% (-41.8% tot) | **47.5%** (-67.8% tot) | [ablation](traces/ablation_40_gemma_4b.json) |

- **Model-tier hypothesis (pending 10-model / multi-seed validation):** On `gemini-3-flash-preview`, `router_only` (`33/40`, `82.5%`) is within 1 puzzle of `dag` (`32/40`, `80.0%`) at **-87.0% total tokens**, suggesting strong models may only need 1 routed skill. Conversely, `gpt-4.1-mini` (`45.0%` → `60.0%`) and `gemma-3-4b-it` (`25.0%` → `42.5%`) drop sharply without parallel branches + arbiter.
- **Code-first hierarchy (`graph_auto_override`):** Executing `verified_wins` directly matches or beats `dag` on all 3 models (lifting `gemma-3-4b-it` to **47.5%**) at **-67.8% to -84.0% fewer total tokens** than `flat + graph`.

### 4. Sequential Check & Head-to-Head vs Stockfish `UCI_Elo=1350`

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
<summary>Model Error Profiles (3-arm base DAG run, `N=40`: Exact + Format Fails + Misses = 40; includes branch-reasoning format fails that drop to 0 under `--escalation-reasoning`)</summary>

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
- **Statistical power & repeated-puzzle correlation:** `N=40` puzzles per model gives wide per-model confidence intervals. On the `51.8%` (`207/400`) branch-reasoning study cohort (`evals/paired_stats.py`), `dag` vs `flat + graph` has `37` vs `21` discordant pairs (exact McNemar `p=0.0479`, stratified paired bootstrap 95% CI `[+0.25, +7.50] pp`). However, the same 40 puzzles repeat across all 10 models, and removing `gemma-3-4b-it` (`10` vs `0`, `p=0.0020`) leaves `27` vs `21` (`p=0.4709`). Paired McNemar/CIs for the `51.0%` (`204/400`) recommended policy are not yet computed because `esc_reason_40_*_dag.json` saved only aggregate arm metrics without per-puzzle pass/fail records.
- **Compute parity & reasoning confounding:** Beyond total tokens, `flat` and `flat + graph` make 1 LLM call per ply whereas `dag` makes 2–3 parallel calls (+ optional 1 escalation call), which affects latency and rate limits. Under the recommended policy (`N=400`), the **-53.3%** total token reduction (`-50.8%` input, `-66.5%` output) combines both DAG pruning and turning off branch reasoning on the 4 reasoning-capable models; on the **7 non-thinking 3-arm runs** (6 non-thinking models plus `nemotron-3.5-lightning` in non-thinking mode, isolating architecture), `dag` cuts total tokens by **-47.4%** (`-49.7%` input, `+42.8%` output: `26.9k` → `38.4k`). Output-token bloat occurs only when `--reasoning` is enabled on every branch (**+94.0%** across the 10-model study cohort, `299.0k` → `580.1k`; **+98.6%** across the 4 reasoning-capable models, `276.9k` → `549.8k`).

### Next Ablations / Open Work

1. **Expand `router_only`, `graph_auto_override`, and `flat + graph (non-thinking)` to all 10 models:** Currently `router_only` and `graph_auto_override` are measured on 3 models (`N=40`, single seed); adding `flat + graph (non-thinking)` on the 4 reasoning models will also separate architecture savings from reasoning-policy savings, and enable paired McNemar/CI for the `51.0%` recommended policy.
2. **Cluster-bootstrap across puzzle IDs:** `evals/paired_stats.py` computes exact McNemar and stratified paired bootstrap on the 10 `traces/reason_40_*_3arm.json` summaries; puzzle-level cluster-bootstrap remains open until per-puzzle JSONL records are archived for all 10 models.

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

In plain English, the benchmark points to three practical rules for building skills in other domains (SQL, code review, support, ops):

| Situation / Model Tier | Recommended Pattern | Why |
| :--- | :--- | :--- |
| **Deterministic check finds a verified fix/answer** | `auto-override` (`0` LLM tokens) | Don't ask an LLM to re-discover what AST/schema/lint/state checks already proved (**-67.8% to -84.0%** tokens). |
| **Frontier / strong models** (`gemini-3-flash` class) | `router_only` (1 routed skill, 1 call) | Hypothesis (`N=40`): start with `router_only` (~87% fewer tokens) and validate against `dag` on your task. |
| **Mid / small models** (`gpt-4.1-mini`, `gemma-3-4b` class) | `DAG + arbiter` (2–3 leaves + `non-think`) | Single-call routing drops accuracy on smaller models; parallel ≤50-line leaves + deterministic filtering recover it. |
| **Reasoning-capable models on conflicts** | `--escalation-reasoning` (conflict only) | Never enable thinking on every branch (**+98.6% output** bloat, format drift); escalate with thinking only when branches disagree (**-58.7% total tokens**). |
| **Ultra-tiny models** (`gpt-4.1-nano` class) | Test `flat + deterministic facts` vs `dag` | Gate on `N >= 30` paired cases; if `dag` trails, keep `flat + deterministic facts`. |

*(Note: the 90-ply sequential check and 2-game Stockfish matches verify handoff and pipeline stability, not a full playing-strength rating.)*
- **Template:** [`dag-skill-builder`](https://github.com/antoxar/dag-skill-builder) packages these `SKILL.md` sizing rules, model-tier routing conditions, escalation-only reasoning policy, and `evals/node_eval_template.py` contract checks for other domains.

## Epilogue: Building Skills Beyond Chess

Chess is only the testbed here—as an engineering hypothesis for domains we did not directly benchmark (**SRE log triage, CI/CD diagnostics, code review, SQL/schema checks, and local NPU / on-device models** where frontier cloud models are too expensive, slow, or unnecessary):

1. **Write, test, and research every skill like code:** Separate deterministic checks into code first, keep each skill short and single-purpose, pin hashes, log traces, and run contract + `N >= 30` A/B evals before shipping an edit.
2. **Follow the code-first hierarchy (`auto-override` → `router_only` → `DAG + arbiter`):** Execute code-verified answers directly (`0` LLM tokens) first. For the remaining cases, match topology to model capability—use single-skill routing (`router_only`) when a strong model already handles isolated context, and use multi-branch `DAG + arbiter` when mid-sized or small/local models need parallel checks and deterministic filtering.
3. **Reserve reasoning for conflicts:** Keep branches non-thinking and enable reasoning only on conflict escalation (never on every parallel branch), and verify the final policy against a non-thinking monolithic baseline on your target model.

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

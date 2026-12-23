# chess-skill-dag-benchmark

A framework-free Python benchmark measuring how prompt structure, deterministic pre-computation, and context pruning affect LLM decision accuracy and token cost. Chess provides a strict, zero-ambiguity testbed where every ply has legal-move constraints, distinct game phases, and an objective centipawn oracle via Stockfish.

**TL;DR:** `-40.0%` input tokens across 10 models (`-47.7%` excl. `2048`-tok Nemotron retries) · `41.0%` vs `38.8%` (`flat_with_graph`) vs `25.5%` (`flat`) · `100%` node/edge contract coverage (`19/19` nodes, `7/7` edges) · `0` LLM tokens for feature extraction, routing, and arbitration.

```mermaid
flowchart LR
    P["Board (FEN + ply)"] --> OB{"opening_book (0 tok)"}
    OB -->|"Hit"| BK["Book Move (0 LLM calls)"]
    OB -->|"Miss"| FE["extract_features (0 tok)"]
    FE --> R["router: 2-3 skills (0 tok)"]
    R --> PT["patterns + tactical graph (0 tok)"]
    PT --> FR["frame_isolation + leak check (0 tok)"]
    FR --> SK["Active *.SKILL.md (<=50 lines)"]
    SK --> ARB["arbiter (0 tok)"]
    ARB --> TR["JSONL trace + replay + metrics"]
    TR -.->|"offline eval"| SE["smart_escalation_eval.py"]
```

---

## Core Thesis

**Solve deterministically in code first; invoke the LLM—and especially reasoning—only when deterministic logic cannot decide.**

Packing all chess phase rules into one monolithic prompt forces models to spend attention and token budget on irrelevant instructions. Feature-gated DAG routing (`dag`) extracts board state in Python (`0` LLM tokens), computes tactical motifs/verifications deterministically, routes only `2–3` focused micro-skills (`<= 50` lines each), prunes inactive skills behind a `<= 240`-character handoff with leak assertions, and resolves branch proposals via a deterministic arbiter.

- **Focused prompts matter most for weak and schema-sensitive models:** Strong models can partially ignore irrelevant prose in `flat_with_graph`, whereas small models drown in a `3.90k`-token monolith. Isolating `1` micro-skill per branch cuts attention dilution and format drift—lifting `gemma-3-4b-it` **`4x` over `flat` (`5.0%` -> `20.0%`) and `2.67x` over `flat_with_graph` (`7.5%` -> `20.0%`)**, and reducing `claude-haiku-4.5` format failures (`7`/`6` -> `2`).
- **10-model aggregate (`N=400` paired decisions/arm):** `dag` reaches **`41.0%` (`164/400`, `SF30=159`)** vs `38.8%` (`155/400`) for `flat_with_graph` and `25.5%` (`102/400`) for `flat`, cutting input tokens by **`-40.0%`** and total tokens by **`-13.2%`** vs `flat_with_graph`.
- **9-model aggregate (`N=360`/arm, excluding `nvidia/nemotron-3.5-lightning`):** Because `nemotron-3.5-lightning` hit `36–39/40` format failures under `2048`-token reasoning retries, the 9-model aggregate cleanly isolates normal completion behavior: `dag` reaches **`44.2%` (`159/360`, `SF30=154`)** vs `41.9%` (`151/360`) for `flat_with_graph` and `27.8%` (`100/360`) for `flat`, cutting input tokens by **`-47.7%`** and total tokens by **`-26.5%`**.

<details>
<summary>Baseline mechanics: how <code>flat</code> and <code>flat_with_graph</code> work and where they fail</summary>

1. **`flat` (Prose Monolith):** Concatenates all 11 phase and motif skills into every request without the tactical combo graph. Models must filter opening, middlegame, and endgame rules themselves on every ply, scoring `27.8%` (`100/360`) across the 9 non-retry models (`25.5%` across all 10) while consuming `1,336,828` (`1,708,587` across 10) input tokens.
2. **`flat_with_graph` (Monolith + Tactical Graph):** Appends deterministic `patterns` output (tactical combo graph, `verified_wins`, `refuted_forcing`, and historical motifs) to the 11-skill monolith. This lifts 9-model accuracy to `41.9%` (`151/360`), but imposes a `3.90k` input-token/ply average across the 9 models (`3.61k` on OpenAI/Llama tokenizers; `1,404,276` across 360 decisions), leaves strict-schema drift on `claude-haiku-4.5` (`6/40` pre-`5107d30` format failures vs `2/40` on `dag`), and still overwhelms small models (`gemma-3-4b-it`: `7.5%` vs `20.0%` on `dag`).

</details>

<details>
<summary>Artifact example: 21-line micro-skill (<code>skills/tactics_forcing.SKILL.md</code>) and JSONL trace + handoff</summary>

```markdown
---
name: tactics_forcing
description: Forcing-move safety net scanning checks, captures, pins, and double attacks.
triggers:
  - always_active_safety_net
  - in_check == true
---

## Forcing Tactics Checklist
- When in check, enumerate every legal evasion: king move, safe capture, or interposition.
- Evaluate checks and captures strictly by the opponent's best reply: reject spite/empty checks...
- Shortlist top 2 forcing candidates, simulate opponent's sharpest reply to each, and rerank before final choice.
```

Excerpt from [`traces/match_dag_vs_ab3_20261219T221357Z.jsonl`](traces/match_dag_vs_ab3_20261219T221357Z.jsonl) (`ply=18`):

```json
{
  "ply": 18,
  "mode": "dag",
  "active_branches": ["middlegame_attack", "tactics_forcing"],
  "evicted_on_transition": [],
  "selected_move": "b3c2",
  "arbiter": { "reason": "consensus" },
  "handoff_out": {
    "ply": 18,
    "phase": "middlegame",
    "last_move": "b3c2",
    "summary": "b3c2 via consensus: Preserve the key attacking light-squared bishop from exchange..."
  }
}
```

</details>

---

## Evaluation, Testing & Trace Backtesting

Reproducibility and regression detection are enforced across three layers:

1. **Per-Node Contract & Unit Testing ([`tests/test_dag_nodes.py`](tests/test_dag_nodes.py)):**
   - Covers `19/19` graph nodes (`8` deterministic pipeline nodes + `11` `*.SKILL.md` files) and `7/7` core edges, plus [`tests/test_dag_contracts.py`](tests/test_dag_contracts.py).
   - Verifies zero-token deterministic extraction, `<= 240`-char handoffs, `assert_no_evicted_leak` prompt-isolation guards, `sha256` skill pinning, and ground-truth-free escalation triggers.
   - Run via `make eval` (`ruff check src evals tests`, `pytest -q`, and mock end-to-end evals).

2. **Benchmark Harness & Statistical Scoring ([`evals/open_vs_closed_eval.py`](evals/open_vs_closed_eval.py)):**
   - Evaluates all 10 models via **OpenRouter** (`https://openrouter.ai/api/v1`) on [`data/lichess_100_puzzles.json`](data/lichess_100_puzzles.json) (`puzzle_set_sha256`: `sha256:aeeb762ae84b93a043779065d0a9a71bf5403734e7886a4019a2f369919346bb`), `seed=42`, `N=40`, `--no-opening-book`, `--reasoning` (`LLM_MAX_TOKENS=2048`), `temperature=0.0`.
   - Computes exact move match, deterministic Stockfish centipawn verification (`SF30`: move within `<= 30 cp` of Stockfish best play), Wilson 95% confidence intervals, paired McNemar tests, and a 3-way failure taxonomy (`illegal_or_format_failure`, `legal_blunder`, `wrong_but_reasonable`).

3. **Trace-Driven Backtesting & Single-Ply Replay ([`src/replay.py`](src/replay.py), [`src/trace.py`](src/trace.py)):**
   - `diff_eval.py` and `DAGRunner(..., trace_path=...)` write immutable `traces/*.jsonl` records (frozen `FEN`, `legal_moves`, active `SKILL.md` `sha256` hashes, branch outputs, and arbiter reason; `execution_path` on `flat_with_graph` was added after the 10-model benchmark runs).
   - `evals/open_vs_closed_eval.py` writes summary JSON reports (`traces/reason_40_*_[34]arm.json`) as regression baselines; `src/replay.py` replays a single frozen ply against a modified `SKILL.md` and `find_first_divergence` (`src/trace.py`) pinpoints behavioral diffs without re-running full matches (walkthrough in [`docs/DEBUGGING_A_LOST_GAME.md`](docs/DEBUGGING_A_LOST_GAME.md)).

<details>
<summary>Per-node contract matrix (<code>19/19</code> nodes verified in <code>tests/test_dag_nodes.py</code>)</summary>

| Node | LLM Tokens | Verified Contract (`tests/test_dag_nodes.py`) |
| :--- | ---: | :--- |
| `opening_book` | `0` | Book `FEN` returns a legal move with `0` tokens and `0` LLM calls (disabled via `--no-opening-book` in benchmarks) |
| `extract_features` | `0` | Extracts queens, opposite-colored bishops (`OCB`), `non_pawn_king_count`, `in_check`, and `legal_moves` |
| `router` | `0` | Selects `2–3` phase-appropriate micro-skills and pins `sha256` file hashes |
| `patterns` | `0` | `E1-E3 / S1-S4` tactical detectors and combo graph emit `verified_wins` and `refuted_forcing` lines |
| `frame_isolation` | `0` | Caps handoff state at `<= 240` chars; `assert_no_evicted_leak` verifies pruned skill text never enters prompt context |
| `micro_skill` (x11) | LLM | Valid YAML frontmatter, `<= 50` lines per skill, structured JSON output with legal UCI move |
| `arbiter` | `0` | Resolves branch proposals via consensus, `refuted_moves` filtering, verified-move priority, confidence gap, or fallback |
| `smart_escalation` | `0` (gate) | Offline eval (`evals/smart_escalation_eval.py`): `flag_bad_decision` flags blunders without leaking ground truth |
| `replay_trace` | `0` | Replays a frozen ply from a recorded trace with an edited `SKILL.md`; `src/trace.py` computes `find_first_divergence` |

</details>

---

## 10-Model 3-Arm Benchmark (`N=40`/model, `--reasoning`, `--no-opening-book`)

Every count below comes directly from the committed JSON reports in `traces/reason_40_*_[34]arm.json` (`N=400` paired decisions per arm). `SF30` denotes moves within `<= 30 cp` of Stockfish's best line; `fail` denotes `illegal_or_format_failure` when non-zero.

| Model | `flat` (Monolith) | `flat_with_graph` (Monolith + Graph) | `dag` (Routed + Pruned + Graph) | `dag` vs `flat_with_graph` Tokens | Committed Trace |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `google/gemini-3-flash-preview` | `26/40` (`65.0%`, `SF30=24`, `152,938` in / `82,330` out, `1` fail) | `32/40` (`80.0%`, `SF30=29`, `160,496` in / `79,804` out) | `31/40` (`77.5%`, `SF30=29`, `84,318` in / `183,832` out) | **`-47.5%` in** (`+11.6%` tot) | [`traces/reason_40_3_flash_3arm.json`](traces/reason_40_3_flash_3arm.json) |
| `deepseek/deepseek-chat` | `10/40` (`25.0%`, `139,046` in / `4,711` out) | `17/40` (`42.5%`, `145,793` in / `4,765` out) | **`19/40` (`47.5%`, `76,007` in / `10,174` out)** | **`-47.9%` in** (`-42.8%` tot) | [`traces/reason_40_deepseek_chat_3arm.json`](traces/reason_40_deepseek_chat_3arm.json) |
| `openai/gpt-4.1-mini` | `10/40` (`25.0%`, `137,895` in / `4,295` out) | `19/40` (`47.5%`, `144,527` in / `4,555` out) | **`19/40` (`47.5%`, `74,007` in / `9,601` out)** | **`-48.8%` in** (`-43.9%` tot) | [`traces/reason_40_gpt41_mini_4arm.json`](traces/reason_40_gpt41_mini_4arm.json) |
| `anthropic/claude-haiku-4.5` | `13/40` (`32.5%`, `201,386` in / `68,883` out, `7` fail) | `17/40` (`42.5%`, `205,067` in / `63,972` out, `6` fail) | **`18/40` (`45.0%`, `SF30=17`, `104,019` in / `119,446` out, `2` fail)** | **`-49.3%` in** (`-16.9%` tot) | [`traces/reason_40_haiku_45_4arm.json`](traces/reason_40_haiku_45_4arm.json) |
| `google/gemini-2.5-flash-lite` | `10/40` (`25.0%`, `SF30=9`, `145,195` in / `37,503` out) | `17/40` (`42.5%`, `SF30=16`, `156,661` in / `38,390` out, `1` fail) | **`17/40` (`42.5%`, `SF30=17`, `85,048` in / `90,019` out, `1` fail)** | **`-45.7%` in** (`-10.2%` tot) | [`traces/reason_40_flash_lite_3arm.json`](traces/reason_40_flash_lite_3arm.json) |
| `openai/gpt-4o-mini` | `12/40` (`30.0%`, `137,895` in / `3,837` out) | `15/40` (`37.5%`, `144,527` in / `3,933` out) | **`17/40` (`42.5%`, `SF30=16`, `74,236` in / `8,721` out)** | **`-48.6%` in** (`-44.1%` tot) | [`traces/reason_40_gpt4o_mini_4arm.json`](traces/reason_40_gpt4o_mini_4arm.json) |
| `meta-llama/llama-3.3-70b-instruct` | `8/40` (`20.0%`, `138,951` in / `2,641` out) | `15/40` (`37.5%`, `145,585` in / `2,673` out) | **`15/40` (`37.5%`, `SF30=14`, `77,382` in / `5,596` out, `1` fail)** | **`-46.8%` in** (`-44.0%` tot) | [`traces/reason_40_llama_70b_3arm.json`](traces/reason_40_llama_70b_3arm.json) |
| `openai/gpt-4.1-nano` | `9/40` (`22.5%`, `137,895` in / `4,441` out) | `16/40` (`40.0%`, `144,527` in / `4,908` out) | `15/40` (`37.5%`, `74,632` in / `10,846` out) | **`-48.4%` in** (`-42.8%` tot) | [`traces/reason_40_gpt41_nano_3arm.json`](traces/reason_40_gpt41_nano_3arm.json) |
| `google/gemma-3-4b-it` | `2/40` (`5.0%`, `145,627` in / `4,943` out) | `3/40` (`7.5%`, `157,093` in / `5,174` out) | **`8/40` (`20.0%`, `85,367` in / `11,902` out, `1` fail)** | **`-45.7%` in** (`-40.1%` tot) | [`traces/reason_40_gemma_4b_3arm.json`](traces/reason_40_gemma_4b_3arm.json) |
| `nvidia/nemotron-3.5-lightning` | `2/40` (`5.0%`, `371,759` in / `163,489` out, `39` fail) | `4/40` (`10.0%`, `385,975` in / `162,056` out, `37` fail) | **`5/40` (`12.5%`, `339,786` in / `350,828` out, `36` fail)** | **`-12.0%` in** (`+26.0%` tot, `2048`-tok retries) | [`traces/reason_40_nemotron_lightning_3arm.json`](traces/reason_40_nemotron_lightning_3arm.json) |
| **9-Model Aggregate (`N=360`/arm, excl. Nemotron)** | `100/360` (`27.8%`), `SF30=97`, `1,336,828` in / `213,584` out (`1,550,412` tot), `8` fail | `151/360` (`41.9%`), `SF30=147`, `1,404,276` in / `208,174` out (`1,612,450` tot), `7` fail | **`159/360` (`44.2%`)**, `SF30=154`, `735,016` in / `450,137` out (`1,185,153` tot), `5` fail | **`-47.7%` in** (`-26.5%` tot) | First 9 committed JSON reports above |
| **10-Model Aggregate (`N=400`/arm, all models)** | `102/400` (`25.5%`), `SF30=99`, `1,708,587` in / `377,073` out (`2,085,660` tot), `47` fail | `155/400` (`38.8%`), `SF30=151`, `1,790,251` in / `370,230` out (`2,160,481` tot), `44` fail | **`164/400` (`41.0%`)**, `SF30=159`, `1,074,802` in / `800,965` out (`1,875,767` tot), `41` fail | **`-40.0%` in** (`-13.2%` tot) | All 10 committed JSON reports above |

### Balanced 50/50 White/Black Sequential Benchmark (`N=90`, Non-Reasoning)

Across 3 full-game sequences in [`data/past_games_sequences.json`](data/past_games_sequences.json) (`reset_router: true` at game boundaries, `--no-opening-book`, `45` White + `45` Black plies), `google/gemini-3-flash-preview` (non-reasoning, [`traces/apple_wb90_3_flash_v5_dag_graph.json`](traces/apple_wb90_3_flash_v5_dag_graph.json)) records:

- **`flat`:** `37/90` (`41.1%` exact, `SF30=64`, `332,611` input tokens)
- **`dag`:** **`40/90` (`44.4%` exact, `SF30=68`, `155,984` input tokens — `-53.1%` input tokens)**

---

## Setup & CLI Commands

```bash
# Install dependencies
uv venv && uv pip install -e ".[dev]" && cp .env.example .env

# Run lint, 100% node-contract unit tests (tests/test_dag_nodes.py), and mock evals
make eval

# Run unit tests or linter directly
.venv/bin/pytest -q
.venv/bin/ruff check src evals tests

# Reproduce a 3-arm live benchmark run via OpenRouter (requires OPENROUTER_API_KEY and stockfish)
LLM_MOCK=0 LLM_BASE_URL=https://openrouter.ai/api/v1 LLM_MAX_TOKENS=2048 \
.venv/bin/python -m evals.open_vs_closed_eval \
  --puzzles data/lichess_100_puzzles.json \
  --n 40 --seed 42 \
  --arms flat,flat_with_graph,dag \
  --models google/gemini-3-flash-preview \
  --no-opening-book --reasoning --stockfish \
  --out traces/reason_40_3_flash_3arm.json

# Replay a single frozen ply from a recorded match trace with a modified skill
.venv/bin/python -m src.replay \
  --trace traces/match_dag_vs_ab3_20261219T221357Z.jsonl \
  --ply 46 \
  --skill skills/tactics_forcing.SKILL.md \
  --mock
```

---

## Conclusions & Honest Trade-Offs

- **Consistent input-token savings and modest accuracy lift over `flat_with_graph`:** Across the 9 non-retry models, `dag` cuts input tokens by `-45.7%` to `-49.3%` (`-47.7%` aggregate) while beating `flat` by `+16.4 pp` and `flat_with_graph` by `+2.2 pp` (`159/360` vs `151/360`). Per-model accuracy gains over `flat_with_graph` are largest on `gemma-3-4b-it` (`+12.5 pp`), `deepseek-chat` (`+5.0 pp`), `gpt-4o-mini` (`+5.0 pp`), and `claude-haiku-4.5` (`+2.5 pp`), while mid/large models (`gpt-4.1-mini`, `2.5-flash-lite`, `llama-3.3-70b`, `3-flash`, `gpt-4.1-nano`) sit at parity (`-2.5` to `0.0 pp`). Including `nvidia/nemotron-3.5-lightning` (`36–39/40` `2048`-tok truncations), `dag` leads at `41.0%` vs `38.8%` vs `25.5%` (`-40.0%` in, `-13.2%` total).
- **Why code-first + selective LLM is the real takeaway:** On `all_puzzles[:40]`, deterministic Python search (`build_combination_graph`) alone finds `12/40` (`30.0%`) exact answers with `0` LLM calls—accounting for `+14.1 pp` (`flat` `27.8%` -> `flat_with_graph` `41.9%`). Today `DAGRunner` still invokes all `2–3` LLM branches even when `verified_wins` is non-empty; short-circuiting clear deterministic wins (just as `opening_book` skips book plies) and reserving `--reasoning` strictly for arbiter conflicts (`--escalation-reasoning`) is the direct path to cutting both input and output LLM cost to only the positions that actually require model judgment.
- **Small-model lift & schema reliability:** `gemma-3-4b-it` jumps `4x` over `flat` (`5.0%` -> `20.0%`) and `2.67x` over `flat_with_graph` (`7.5%` -> `20.0%`), while `claude-haiku-4.5` format failures drop from `7`/`6` down to `2` (under pre-`5107d30` retry accounting; `3`/`4` vs `2` under current `HEAD`).
- **Statistical scope & single-ply boundaries:** At `N=40`, `3/10` models reach `p < 0.05` for `flat` vs `dag` (`gpt-4.1-mini`, `deepseek-chat`, `gemma-3-4b-it`), and `flat_with_graph` vs `dag` paired McNemar was added after the 10-model JSONs were recorded. Because `lichess_100_puzzles.json` sets `reset_router: true`, the 10-model `N=40` runs test stateless single-ply routing (`0` handoffs/transitions; stateful pruning is exercised in `apple_wb90`).
- **Parallel `--reasoning` inflates output tokens on thinking models:** Non-thinking models cut *total* tokens (`in + out`) by `-40.1%` to `-44.1%`, whereas forcing `--reasoning` on every parallel branch of thinking models (`gemini-3-flash-preview`, `gemini-2.5-flash-lite`, `claude-haiku-4.5`) multiplies output tokens (`2.16x` aggregate across 9 models; `+11.6%` total on `3-Flash`). Production deployments on thinking models should keep branch calls non-reasoning and reserve reasoning for escalation (`--escalation-reasoning`).
- **Remote API latency vs. local KV-cache efficiency:** Over remote HTTP APIs without prefix caching, fanning out `2–3` branch calls adds round-trip latency relative to `flat`. On local or self-hosted serving engines, short phase-routed prompts shrink prefill compute and per-request KV-cache memory.

## License

[Apache 2.0](LICENSE)

*Personal research project; views and benchmarks are my own and not affiliated with any employer.*

# chess-skill-dag-benchmark

A framework-free Python benchmark testing how prompt structure, deterministic pre-computation, and context pruning affect LLM decision accuracy and token cost.

**TL;DR:** `-40.0%` input tokens across 10 models (`-47.7%` excl. `2048`-tok Nemotron retries) · `100%` node coverage (`19/19` nodes, `7/7` edges) · `0` LLM tokens on feature extraction, routing, and arbitration.

Chess is a clean stress test for skill routing: every ply has strict legality rules, distinct game phases (opening, tactical middlegame, positional middlegame, endgame), and an objective centipawn oracle via Stockfish. One distracted rule or noisy instruction produces a measurable blunder.

## Core Thesis

Putting every instruction into a single monolithic prose prompt (`flat`) creates two compounding problems:

1. **Irrelevant instructions compete for attention and budget.** Packing all 11 phase and motif guides into every call forces the model to process endgame opposition rules during a sharp middlegame attack, and opening development rules in a rook endgame. Across 9 models (`N=360` paired decisions), prose-only `flat` scores `27.8%` exact accuracy (`100/360`) while consuming `1,336,828` input tokens.
2. **Adding deterministic tactical context to a monolith (`flat_with_graph`) improves accuracy on large models, but still pays a ~3.6k-input-token-per-decision tax (~3.9k mean including tokenizer overhead) and drowns small models.** Appending tactical combo graphs and verified/refuted forcing sequences lifts aggregate accuracy to `41.9%` (`151/360`), yet input cost climbs to `1,404,276` tokens across 360 decisions (`144.5k / 40 = 3.61k` input tokens/ply on standard OpenAI/Llama tokenizers), format failures persist on strict-schema models (`6/40` on `claude-haiku-4.5`), and capacity-constrained models still collapse under the prompt size (`3/40`, `7.5%` on `gemma-3-4b-it`).

**Feature-gated DAG routing + context pruning + deterministic arbitration (`dag`) outperforms both.** Deterministic Python code extracts board features (`0` LLM tokens), routes the position to `2–3` focused micro-skills (`<= 50` lines each), prunes stale phase skills behind a `<= 240`-character handoff with leak assertions, injects the tactical combo graph only into relevant branches, and resolves branch proposals through a deterministic arbiter with selective escalation. Across the same 9-model suite, `dag` reaches `44.2%` exact accuracy (`159/360`, `SF30=154`) while cutting input tokens by `-47.7%` vs `flat_with_graph` (`735,016` vs `1,404,276`) and `-45.0%` vs `flat`.

---

## Architecture & Per-Node Contracts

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
    ARB --> SE["smart_escalation gate (0 tok)"]
    SE --> TR["JSONL trace + replay + metrics"]
```

Every decision writes an immutable trace (`traces/*.jsonl`) recording the input `FEN`, routed branch IDs, `sha256` hashes of the active `SKILL.md` files, branch proposals, and the arbiter decision reason. `tests/test_dag_nodes.py` enforces unit contracts across all `19/19` graph nodes (`8` deterministic pipeline nodes + `11` `*.SKILL.md` files) and `7/7` core edges:

<details>
<summary>Artifact example: a 21-line micro-skill (<code>skills/tactics_forcing.SKILL.md</code>) and a recorded JSONL trace + handoff</summary>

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

Excerpt from `traces/match_dag_vs_ab3_20261219T221357Z.jsonl` (`ply=18`):

```json
{
  "ply": 18,
  "mode": "dag",
  "active_branches": ["middlegame_attack", "tactics_forcing"],
  "evicted_on_transition": [],
  "selected_move": "b3c2",
  "arbiter_reason": "consensus",
  "handoff_out": {
    "ply": 18,
    "phase": "middlegame",
    "last_move": "b3c2",
    "summary": "b3c2 via consensus: Preserve the key attacking light-squared bishop from exchange..."
  }
}
```

</details>

| Node | LLM Tokens | Verified Contract (`tests/test_dag_nodes.py`) |
| :--- | ---: | :--- |
| `opening_book` | `0` | Book `FEN` returns a legal move with `0` tokens and `0` LLM calls (disabled via `--no-opening-book` in model benchmarks) |
| `extract_features` | `0` | Extracts queens, opposite-colored bishops (`OCB`), `non_pawn_king_count`, `in_check`, and legal move set |
| `router` | `0` | Selects `2–3` phase-appropriate micro-skills and pins `sha256` file hashes |
| `patterns` | `0` | `E1-E3 / S1-S4` tactical detectors and combo graph emit `verified_wins` and `refuted_forcing` lines |
| `frame_isolation` | `0` | Caps handoff state at `<= 240` chars; `assert_no_evicted_leak` verifies pruned skill text never enters prompt context |
| `micro_skill` (x11) | LLM | Valid YAML frontmatter, `<= 50` lines per skill, structured JSON output with legal UCI move |
| `arbiter` | `0` | Resolves branch proposals via consensus, `refuted_moves` filtering, verified-move priority, confidence gap, or safe fallback |
| `smart_escalation` | `0` (gate) | `flag_bad_decision` flags unresolved conflicts or blunders and triggers targeted escalation without leaking ground truth |
| `replay_trace` | `0` | Replays a frozen ply from a recorded trace with an edited `SKILL.md` and computes `find_first_divergence` |

---

## Methodology & Measurements

All 10 models in the primary ablation are evaluated via **OpenRouter** (`https://openrouter.ai/api/v1`) under identical conditions via `evals/open_vs_closed_eval.py` (alongside Google **Gemini** models evaluated both via OpenRouter and via Antigravity CLI subagents):

- **Pinned dataset:** [`data/lichess_100_puzzles.json`](data/lichess_100_puzzles.json) (`puzzle_set_sha256`: `sha256:aeeb762ae84b93a043779065d0a9a71bf5403734e7886a4019a2f369919346bb`).
- **Sampling & decoding:** `seed=42`, `N=40` puzzles per arm, `--no-opening-book` (every ply is answered by the model, zero static book shortcuts), `--reasoning` enabled (`LLM_MAX_TOKENS=2048`), `temperature=0.0`.
- **Scoring & statistics:** Exact puzzle best-move match (`correct`), deterministic Stockfish centipawn verification (`SF30`: move within `<= 30 cp` of Stockfish best move, distinguishing true blunders from alternative winning lines), Wilson 95% confidence intervals, paired McNemar tests, and a 3-way failure taxonomy:
  - `illegal_or_format_failure`: malformed JSON, missing move field, or illegal UCI move.
  - `legal_blunder`: legal move losing `> 100 cp` against Stockfish best play.
  - `wrong_but_reasonable`: non-exact legal move that is not a gross blunder.
- **Three controlled arms:**
  - `flat`: structured monolithic prose prompt containing all 11 chess skills, without the tactical combo graph.
  - `flat_with_graph`: the same monolithic prose prompt augmented with the deterministic tactical combo graph and historical/phase motifs.
  - `dag`: deterministic feature-gated routing to `2–3` specialized branch skills (pruning inactive skills) + tactical combo graph + deterministic arbiter and escalation gate.

---

## 10-Model 3-Arm Benchmark (`N=40` per model, `--reasoning`, `--no-opening-book`)

Every number below comes directly from the committed report files in `traces/reason_40_*_[34]arm.json` (`N=400` paired decisions per arm across 10 models). `SF30` denotes moves within `<= 30 cp` of Stockfish's top line where reported in the trace summary; `fail` denotes `illegal_or_format_failure` when non-zero.

| Model | `flat` (Monolith) | `flat_with_graph` (Monolith + Graph) | `dag` (Routed + Pruned + Graph) | `dag` vs `flat_with_graph` Tokens | Committed Trace |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `google/gemini-3-flash-preview` | `26/40` (`65.0%`, `SF30=24`, `152,938` in / `82,330` out) | `32/40` (`80.0%`, `SF30=29`, `160,496` in / `79,804` out) | `31/40` (`77.5%`, `SF30=29`, `84,318` in / `183,832` out) | **`-47.5%` in** | [`traces/reason_40_3_flash_3arm.json`](traces/reason_40_3_flash_3arm.json) |
| `deepseek/deepseek-chat` | `10/40` (`25.0%`, `139,046` in / `4,711` out) | `17/40` (`42.5%`, `145,793` in / `4,765` out) | **`19/40` (`47.5%`, `76,007` in / `10,174` out)** | **`-47.9%` in** (`-42.8%` total) | [`traces/reason_40_deepseek_chat_3arm.json`](traces/reason_40_deepseek_chat_3arm.json) |
| `openai/gpt-4.1-mini` | `10/40` (`25.0%`, `137,895` in / `4,295` out) | `19/40` (`47.5%`, `144,527` in / `4,555` out) | **`19/40` (`47.5%`, `74,007` in / `9,601` out)** | **`-48.8%` in** (`-43.9%` total) | [`traces/reason_40_gpt41_mini_4arm.json`](traces/reason_40_gpt41_mini_4arm.json) |
| `anthropic/claude-haiku-4.5` | `13/40` (`32.5%`, `201,386` in / `68,883` out, `7` fail) | `17/40` (`42.5%`, `205,067` in / `63,972` out, `6` fail) | **`18/40` (`45.0%`, `SF30=17`, `104,019` in / `119,446` out, `2` fail)** | **`-49.3%` in** (`-16.9%` total) | [`traces/reason_40_haiku_45_4arm.json`](traces/reason_40_haiku_45_4arm.json) |
| `google/gemini-2.5-flash-lite` | `10/40` (`25.0%`, `SF30=9`, `145,195` in / `37,503` out) | `17/40` (`42.5%`, `SF30=16`, `156,661` in / `38,390` out, `1` fail) | **`17/40` (`42.5%`, `SF30=17`, `85,048` in / `90,019` out, `1` fail)** | **`-45.7%` in** (`-10.2%` total) | [`traces/reason_40_flash_lite_3arm.json`](traces/reason_40_flash_lite_3arm.json) |
| `openai/gpt-4o-mini` | `12/40` (`30.0%`, `137,895` in / `3,837` out) | `15/40` (`37.5%`, `144,527` in / `3,933` out) | **`17/40` (`42.5%`, `SF30=16`, `74,236` in / `8,721` out)** | **`-48.6%` in** (`-44.1%` total) | [`traces/reason_40_gpt4o_mini_4arm.json`](traces/reason_40_gpt4o_mini_4arm.json) |
| `meta-llama/llama-3.3-70b-instruct` | `8/40` (`20.0%`, `138,951` in / `2,641` out) | `15/40` (`37.5%`, `145,585` in / `2,673` out) | **`15/40` (`37.5%`, `SF30=14`, `77,382` in / `5,596` out, `1` fail)** | **`-46.8%` in** (`-44.0%` total) | [`traces/reason_40_llama_70b_3arm.json`](traces/reason_40_llama_70b_3arm.json) |
| `openai/gpt-4.1-nano` | `9/40` (`22.5%`, `137,895` in / `4,441` out) | `16/40` (`40.0%`, `144,527` in / `4,908` out) | `15/40` (`37.5%`, `74,632` in / `10,846` out) | **`-48.4%` in** (`-42.8%` total) | [`traces/reason_40_gpt41_nano_3arm.json`](traces/reason_40_gpt41_nano_3arm.json) |
| `google/gemma-3-4b-it` | `2/40` (`5.0%`, `145,627` in / `4,943` out) | `3/40` (`7.5%`, `157,093` in / `5,174` out) | **`8/40` (`20.0%`, `85,367` in / `11,902` out, `1` fail)** | **`-45.7%` in** (`-40.1%` total) | [`traces/reason_40_gemma_4b_3arm.json`](traces/reason_40_gemma_4b_3arm.json) |
| `nvidia/nemotron-3.5-lightning` | `2/40` (`5.0%`, `371,759` in / `163,489` out, `39` fail) | `4/40` (`10.0%`, `385,975` in / `162,056` out, `37` fail) | **`5/40` (`12.5%`, `339,786` in / `350,828` out, `36` fail)** | **`-12.0%` in** (`2048`-tok reasoning retries) | [`traces/reason_40_nemotron_lightning_3arm.json`](traces/reason_40_nemotron_lightning_3arm.json) |
| **10-Model Aggregate (`N=400`/arm)** | **`102/400` (`25.5%`)**, `SF30=99`, `1,708,587` in / `377,073` out (`2,085,660` tot), `47` fail | **`155/400` (`38.8%`)**, `SF30=151`, `1,790,251` in / `370,230` out (`2,160,481` tot), `44` fail | **`164/400` (`41.0%`)**, `SF30=159`, `1,074,802` in / `800,965` out (`1,875,767` tot), `41` fail | **`-40.0%` in** (`-47.7%` excl. Nemotron), **`-13.2%` total** | All 10 committed JSON reports above |

---

## Additional Verified Slices & Diagnostics

### Balanced 50/50 White/Black Sequential Benchmark (`N=90`, Non-Reasoning)

To verify stateful multi-ply routing and frame pruning across full game transitions (`reset_router: true` only at game boundaries, `--no-opening-book`, `45` White plies + `45` Black plies across 3 recorded games in [`data/past_games_sequences.json`](data/past_games_sequences.json)), `google/gemini-3-flash-preview` (non-reasoning, [`traces/apple_wb90_3_flash_v5_dag_graph.json`](traces/apple_wb90_3_flash_v5_dag_graph.json)) records:

- **`flat`:** `37/90` (`41.1%` exact, `SF30=64`, `332,611` input tokens)
- **`dag`:** `40/90` (`44.4%` exact, `SF30=68`, `155,984` input tokens — **`-53.1%` input tokens**)

### Antigravity CLI Subagents (`N=40`, `seed=42`, Full DAG Context vs `N=16` Bare Baseline)

Evaluated independently through Antigravity CLI subagent invocations (not OpenRouter HTTP, no Stockfish/engine access):

- **Full DAG Context (`N=40`, `seed=42` — same puzzle set as the 10-model table above, with `branches`, `dag_stage_context` tactical graph, and `skills/*.SKILL.md`):**
  - **`Gemini Neon (Medium)`:** `40/40` legal moves, **`38/40` (`95.0%`)** exact match, **`35/40` (`87.5%`)** within `<= 30 cp` of Stockfish.
  - **`Gemini Hydrogen (Medium)`:** `40/40` legal moves, **`33/40` (`82.5%`)** exact match, **`30/40` (`75.0%`)** within `<= 30 cp` of Stockfish.
- **Bare No-DAG Baseline (`N=16`, `8W + 8B` raw FENs without DAG routing or tactical graph):**
  - **`Gemini Neon (Medium)`:** `16/16` legal, `9/16` (`56.2%`) exact, `13/16` (`81.2%`) within `<= 30 cp` (`11.9` avg cp loss).
  - **`Gemini Hydrogen (Medium)`:** `16/16` legal, `9/16` (`56.2%`) exact, `12/16` (`75.0%`) within `<= 30 cp` (`12.4` avg cp loss).

### Lost-Game Debugging & Single-Ply Replay

Because every routed decision persists its frozen feature frame, `SKILL.md` hashes, and branch outputs in JSONL, fixing a bad move does not require re-running a full match. [`docs/DEBUGGING_A_LOST_GAME.md`](docs/DEBUGGING_A_LOST_GAME.md) walks through inspecting a lost game in [`traces/match_dag_vs_ab3_20261219T221357Z.jsonl`](traces/match_dag_vs_ab3_20261219T221357Z.jsonl), isolating ply 46, and replaying that single node against an updated skill file via `src/replay.py`.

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

# Reproduce a 3-arm live benchmark run (requires OPENROUTER_API_KEY and stockfish on PATH)
LLM_MAX_TOKENS=2048 .venv/bin/python -m evals.open_vs_closed_eval \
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

## Engineering Conclusions & Boundary Conditions

### Why `dag` outperforms `flat` and `flat_with_graph`

1. **Consistent ~48% input-token reduction across all 9 models:** `dag` drops aggregate input consumption from `1,404,276` (`flat_with_graph`) and `1,336,828` (`flat`) down to `735,016` tokens (`-45.7%` to `-49.3%` on every tested model), because deterministic routing and frame isolation prune `8–9` irrelevant skills before prompt assembly.
2. **Higher aggregate accuracy (`44.2%` vs `41.9%` vs `27.8%`):** `dag` beats `flat` by `+16.4` percentage points (`159/360` vs `100/360`) and edges out `flat_with_graph` (`159/360` vs `151/360`; `SF30`: `154` vs `147`), demonstrating that pruning off-phase prose removes real interference rather than discarding needed context. On `gemini-3-flash-preview`, `dag` matches `flat_with_graph` on Stockfish `<= 30 cp` accuracy (`SF30=29` vs `29`) at nearly half the input tokens.
3. **Large accuracy lift on small, capacity-constrained models:** `gemma-3-4b-it` barely benefits from bolting a tactical graph onto a 3.9k-token monolith (`5.0%` on `flat` -> `7.5%` on `flat_with_graph`), because the long prompt overwhelms a 4B model's attention budget. Pruning unused skills in `dag` quadruples `flat` accuracy to `20.0%` (`8/40`) while cutting total tokens by `-40.1%`.
4. **Fewer schema and format failures:** Shorter, single-purpose branch prompts improve structured-output compliance on models prone to JSON drift under long prompts (`claude-haiku-4.5` drops from `7` format failures on `flat` and `6` on `flat_with_graph` down to `2` on `dag`).
5. **Deterministic arbitration and escalation without ground-truth leakage:** Python pattern detectors (`verified_wins`, `refuted_forcing`), consensus checks, and `flag_bad_decision` filter refuted tactical lines and catch branch disagreements using zero-token board logic before falling back or escalating.

### Honest Trade-Offs & Operating Boundaries

- **Parallel branch `--reasoning` inflates output tokens on thinking models:** Across non-thinking models (`deepseek-chat`, `gpt-4.1-mini`, `gpt-4o-mini`, `llama-3.3-70b`, `gpt-4.1-nano`, `gemma-3-4b`), `dag` cuts *total* tokens (`in + out`) by `-40.1%` to `-44.1%`. However, when `--reasoning` is forced on every branch call for verbose thinking models (`gemini-3-flash-preview`, `gemini-2.5-flash-lite`, `claude-haiku-4.5`), running `2–3` parallel branches multiplies reasoning traces—raising aggregate output tokens across the 9-model suite from `208,174` (`flat_with_graph`) to `450,137` (`dag`). Because output/thinking tokens are billed at higher rates than input tokens, **production deployments on thinking models should keep branch calls non-reasoning and reserve reasoning strictly for arbiter conflicts (`--escalation-reasoning`)**.
- **Remote API latency vs. local KV-cache efficiency:** Over remote HTTP APIs without prefix caching, fanning out `2–3` branch calls plus an occasional escalation call adds wall-clock round-trip latency compared to a single `flat` request. Conversely, on local or self-hosted serving engines, short phase-routed prompts shrink prefill compute, reduce per-request KV-cache memory, and let smaller models run reliably within tight context budgets.

## License

[Apache 2.0](LICENSE)

*Personal research project; views and benchmarks are my own and not affiliated with any employer.*

# chess-skill-dag-benchmark

## The Problem

Most agentic skill setups fail in one of two ways: they stuff every instruction into a single monolithic prompt, or they retrieve a few text chunks via semantic RAG and drop them into the same context window. In both cases, **one LLM context has to arbitrate competing rules at once**—spending tokens on irrelevant instructions, suffering format drift on smaller models, and failing silently when an edit breaks an unrelated phase.

## The Method

This repo benchmarks a **state-driven micro-skill DAG** on chess:

1. **Compute state in code (`0` tokens):** Python extracts board features, tactical combinations, and legal move refutations deterministically before calling any LLM.
2. **Route & prune:** A deterministic router selects only `2–3` relevant micro-skills (`<= 50` lines each) and drops the other `8–9` so pruned rules never enter the prompt.
3. **Isolate & arbitrate:** Each active skill runs in its own stateless context frame (`FEN` + `<= 240`-char handoff, no accumulating chat log). A deterministic arbiter filters refuted lines and resolves the move, escalating to a single LLM call only on conflict.

Everything is contract-tested (`19/19` nodes, `7/7` edges), `sha256`-pinned, and logged to immutable JSONL traces so any bad move can be replayed offline against an edited skill.

> Setup, CLI commands, and trace replay: [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

---

## Architecture

```mermaid
flowchart TD
    IN["Start State: FEN + prev handoff (<=240 chars, no chat history)"]
    IN --> PY["Deterministic Python Prep (0 LLM tokens):<br/>features.py + tactical graph + router.py"]

    PY -->|"Pruned (8-9 of 11 skills)"| PRUNED["Excluded from prompt (0 tokens, 0 distraction)"]
    PY -->|"Active branch 1"| B1["LLM Call 1 (Isolated Frame):<br/>Skill A (<=50 lines) + Board/Tactics + Handoff"]
    PY -->|"Active branch 2"| B2["LLM Call 2 (Isolated Frame):<br/>Skill B (<=50 lines) + Board/Tactics + Handoff"]

    B1 -->|"move_1, plan, conf"| ARB["Arbiter (0 LLM tokens):<br/>filter refuted moves -> consensus / priority rule"]
    B2 -->|"move_2, plan, conf"| ARB

    ARB -->|"Resolved (0 extra tokens)"| OUT["End Output:<br/>UCI move + sanitized handoff (<=240 chars) + JSONL trace"]
    ARB -->|"Conflict"| ESC["Single-pass Escalation (1 LLM call):<br/>resolve competing candidates"] --> OUT
```

---

## What Happened When We Tested It

We compared three arms across **9 models on OpenRouter** (`N=40` puzzles/model, `seed=42`, `--no-opening-book`, `--reasoning`, `max_tokens=4096`, Stockfish `<= 30 cp` check):

1. **`flat`:** All 11 chess skills in one monolithic prompt.
2. **`flat_with_graph`:** The same monolith plus deterministic tactical search (`build_combination_graph`).
3. **`dag`:** Feature-gated routing + pruned branches + tactical graph + arbiter.

**Three things stood out immediately:**
- **Code beats prompts on sharp tactics:** Python tactical search alone finds `14/40` forced wins before the LLM is called. Adding that graph lifts `flat` from `27.5%` to `44.4%` (`flat_with_graph`), and routing it through `dag` pushes the 8-model cohort to **`48.8%`** (`+4.4 pp` over `flat_with_graph`) at **`-49.3%` input tokens** and **`-34.3%` total tokens**.
- **Small models drown in monoliths:** Strong models can mostly ignore irrelevant rules; small ones cannot. Isolating one short skill per call lifts `gemma-3-4b-it` **`4.25x` over `flat` (`10.0% -> 42.5%`)** and **`2.43x` over `flat_with_graph` (`17.5% -> 42.5%`)**, while `claude-haiku-4.5` drops to **`0` format failures**.
- **Running `--reasoning` on every branch is a trap on thinking models:** On `gemini-2.5-flash-lite` (`+3.0%` total) and `nemotron-3.5-lightning` (`+44.4%` total), parallel branches multiply internal thinking tokens. On the other 7 models, `dag` cuts *total* tokens (`in + out`) by **`-21.8%` to `-50.6%`**.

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

On a **90-ply sequential benchmark** ([`data/past_games_sequences.json`](data/past_games_sequences.json), `google/gemini-3-flash-preview`, non-reasoning), `dag` scores `40/90` (`44.4%`, `SF30=68`) vs `flat` `37/90` (`41.1%`, `SF30=64`) using **`-53.1%` fewer input tokens** ([trace](traces/apple_wb90_3_flash_v5_dag_graph.json)).

<details>
<summary>Model Error Profiles (`dag` arm, `N=40`: Format Fails, Blunders, Endgame vs Middlegame)</summary>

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

</details>

---

## Testing, Verified Nodes & How to Extend

Splitting a prompt only helps if you can trust each piece and change one skill without breaking the rest. Every run pins `puzzle_set_sha256` and `sha256` skill hashes, logs immutable JSONL traces, and lets you replay any single ply offline ([`docs/DEBUGGING_A_LOST_GAME.md`](docs/DEBUGGING_A_LOST_GAME.md)).

### Verified Nodes (`19/19` nodes, `7/7` edges in [`tests/test_dag_nodes.py`](tests/test_dag_nodes.py))

`make eval` enforces contracts across all `19` graph nodes (`8` deterministic/pipeline nodes + `11` `*.SKILL.md` micro-skills) and `7` core edges (`42` tests total):
- **`opening_book` (`0` tok):** Known book FENs return a legal move with `0` LLM calls (disabled via `--no-opening-book` in benchmarks).
- **`extract_features` & `router` (`0` tok):** Deterministic board features + phase transitions select `2–3` skills and pin `sha256` hashes.
- **`patterns` (`0` tok):** Tactical search emits `verified_wins` and `refuted_forcing` lines.
- **`frame_isolation` (`0` tok):** Caps handoffs at `<= 240` chars; `assert_no_evicted_leak` proves pruned skill text never enters prompt context.
- **`micro_skill` (x11, LLM):** Valid YAML frontmatter, `<= 50` lines per file, strict JSON output with legal UCI move.
- **`arbiter` & `replay_trace` (`0` tok):** Filters refuted lines, resolves consensus/escalation, and replays a frozen ply against an edited skill (`src/replay.py`, `find_first_divergence` in `src/trace.py`).

### Extending the Graph Safely

1. **Add a micro-skill:** Create `skills/<name>.SKILL.md` (`<= 50` lines, valid YAML `name` and `description`), then add its routing rule in `src/router.py`.
2. **Add a deterministic check:** Put zero-token detectors in `src/features.py` or `src/patterns.py` before reaching for more LLM text.
3. **Keep node contracts green:** Run `make eval` so `tests/test_dag_nodes.py` verifies `100%` node/edge coverage and leak isolation for the new skill.
4. **Backtest before merging:** Replay failing plies from `traces/*.jsonl` with `src/replay.py` and run `evals/open_vs_closed_eval.py` over `N >= 30` cases to confirm the new node improves or matches the baseline.

---

## Why This Method Works in Practice

Across the 8 standard models (`N=320`/arm), `dag` achieves the highest accuracy (**`48.8%`** vs `44.4%` `flat_with_graph` vs `27.5%` `flat`) at **`-49.3%` fewer input tokens** and **`-34.3%` fewer total tokens** (and **`47.2%`**, `-35.2%` input, `-6.8%` total across all 9 models including `nemotron-3.5-lightning`).

The same mechanics transfer directly to any multi-step agentic workflow:

1. **Models degrade when drowning in irrelevant instructions:** Frontier models can mostly ignore unused sections of a large system prompt; smaller and cheaper models cannot. Isolating one `<= 50`-line micro-skill per call lifts `gemma-3-4b-it` **`4.25x` over `flat`** (`10.0% -> 42.5%`) and eliminates JSON format drift on `claude-haiku-4.5` (`0` failures).
2. **Deterministic code beats prose for state, routing, and verification:** State classification, tactical search (`build_combination_graph` finds `14/40` forced wins before any LLM call), and move refutation filtering cost `0` LLM tokens and never hallucinate. Prompts should only handle judgment calls that code cannot compute.
3. **Bounded handoffs prevent context rot:** Passing a `<= 240`-char sanitized summary between steps instead of an ever-growing chat history keeps input size flat across 90+ plies and guarantees pruned instructions never leak across phases.
4. **Reason once on conflict, not on every branch:** Enabling `--reasoning` on every parallel branch multiplies thinking tokens (`+3.0%` total on `flash-lite`, `+44.4%` on `nemotron`). Running fast non-thinking models (`gpt-4.1-mini`, `deepseek-chat`, `llama-3.3-70b-instruct`) on branches and triggering reasoning **once** at the arbiter on disagreement (`--escalation-reasoning`) keeps latency and cost down while preserving accuracy on hard cases.

### Why Use a Wrapper Like This

Prompt engineering in a monolith fails silently: editing one paragraph can break an unrelated phase, and you have no way to isolate which instruction caused a regression. Wrapping your skills in a typed DAG turns prompt iteration into standard software engineering:
- Every node has a unit-tested contract (`19/19` nodes, `7/7` edges).
- Every skill file is `sha256`-pinned in immutable JSONL traces.
- Any failing step can be replayed offline in isolation (`src/replay.py`) and backtested on `N >= 30` cases before merging.

### Build the Same Setup for Your Own Domain

To split your own oversized `SKILL.md` or system prompt into a verified micro-skill DAG with node contracts and replay evals, use the companion skill:
- **[`dag-skill-builder`](https://github.com/antoxar/dag-skill-builder)** — reusable skill and evaluation template (`evals/node_eval_template.py`) for designing, gating, and testing DAG-routed skill graphs.

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

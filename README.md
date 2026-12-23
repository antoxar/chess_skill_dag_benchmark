# chess_skill_dag_benchmark

A small, framework-free Python case study for **evidence-backed skills**: every skill ships with per-node evals and a reproducible flat-vs-routed A/B. Supported claim: **routed DAG matches flat accuracy at ~60–80% fewer input tokens; weak models may gain** (we do not claim DAGs make strong models play stronger).

Chess is a good stress test for this. Every half-move (`ply`) has hard legality rules, distinct phases (opening, middlegame, endgame), and zero room for fuzzy reasoning—one distracted move loses the game.

## Why we split the prompt

When you shove all 11 chess guides and rules into a single "Flat" prompt, the model eats everything: tokens, latency, budget, and attention. Endgame rules pollute opening moves, and the model still makes high-confidence blunders.

Instead, we treat context size as an engineering problem and divide and conquer:
- **Code does the deterministic work (`0` tokens):** Extract board features from the `FEN` (single-line board state), check the opening book, run tactical capture/check lookahead (`E1-E3/S1-S4`), and filter illegal moves in Python.
- **Route only what matters:** Pick `2–3` short micro-skills (`<= 50` lines each) for the current game phase.
- **Prune stale context:** Carry forward a `<= 240`-char handoff summary and assert that evicted skills from earlier phases never leak into the next prompt.
- **Record the DAG for reproducibility:** Every step writes an immutable JSONL trace (`traces/*.jsonl`) containing the `FEN`, routed branches, `sha256` hashes of the exact `SKILL.md` files used, branch outputs, and arbiter choice. When a move goes wrong, we don't guess—we replay that exact frozen node (`src/replay.py`) and diff traces (`find_first_divergence`).
- **Enforce per-node evaluation rules (`100%` coverage):** End-to-end win rates are noisy. Testing every node and edge individually is the only way to get reproducible results and see whether a failure came from routing, a context leak, or a specific skill prompt.

**Note on latency vs. local inference:** Over remote APIs, a multi-node DAG can be slower per move than one flat call (we mitigate this with `0`-token opening book hits and confidence early-exit). For **local inference**, though, smaller pruned prompts mean better KV-cache reuse across the shared prefix, faster prefill, lower VRAM usage, and smaller local models beating larger flat prompts.

## Pipeline

```mermaid
flowchart LR
    P["Board (FEN + ply)"] --> OB{"opening_book (0 tok)"}
    OB -->|"Hit"| BK["Book Move (0 LLM calls)"]
    OB -->|"Miss"| FE["extract_features (0 tok)"]
    FE --> R["router: 2-3 skills (0 tok)"]
    R --> PT["patterns: E1-E3 / S1-S4 (0 tok)"]
    PT --> FR["frame_isolation + leak check (0 tok)"]
    FR --> SK["Active *.SKILL.md (<=50 lines)"]
    SK --> ARB["arbiter (0 tok)"]
    ARB --> SE["smart_escalation gate (0 tok)"]
    SE --> TR["JSONL trace + replay + metrics"]
```

## Per-Node Contracts (`100%` Graph Coverage)

`tests/test_dag_nodes.py` covers all `19/19` nodes (`8` pipeline nodes + `11` `*.SKILL.md` files) and `7/7` core edges:

| Node | LLM Tok | What the test checks |
| :--- | ---: | :--- |
| `opening_book` | `0` | Book `FEN` returns a legal move with `0` tokens and `0` LLM calls |
| `extract_features` | `0` | Queens, opposite-colored bishops (`OCB`), `non_pawn_king_count`, `in_check`, legal moves |
| `router` | `0` | Picks the right phase/opening skills and records `sha256` skill hashes |
| `patterns` | `0` | `E1-E3/S1-S4` detectors emit `verified_wins` and `refuted_forcing` without false positives |
| `frame_isolation` | `0` | Handoff `<= 240` chars; `assert_no_evicted_leak` blocks evicted skill text/hashes |
| `micro_skill` (x11) | LLM | Valid YAML frontmatter, `<= 50` lines, legal move on first try |
| `arbiter` | `0` | Resolves via `consensus`, `refuted_moves` filter, priority/gap, or safe `fallback` |
| `smart_escalation` | `0` (gate) | `flag_bad_decision` catches tactical blunders and escalates only failing nodes |
| `replay_trace` | `0` | Replays a single frozen ply with a swapped `SKILL.md`, checks `find_first_divergence` and `compute_metrics` |

## Setup & Commands

```bash
uv venv && uv pip install -e ".[dev]" && cp .env.example .env
make eval
python -m evals.open_vs_closed_eval --puzzles data/lichess_100_puzzles.json --n 100 --seed 42 --mock
python -m src.replay --trace traces/match_dag_vs_ab3_20261219T221357Z.jsonl --ply 46 --skill skills/tactics_forcing.SKILL.md --mock
```

See [`docs/DEBUGGING_A_LOST_GAME.md`](docs/DEBUGGING_A_LOST_GAME.md) for a step-by-step walkthrough of locating a bad move in a recorded game trace, inspecting the frozen DAG node, and replaying that single ply.

## Open-vs-Closed x Flat-vs-DAG Harness

`evals/open_vs_closed_eval.py` runs the full reproducible matrix in one command (`flat`, `flat_with_tools`, `dag_no_tools`, `dag`) with pinned `puzzle_set_sha256`, `serving_stack`/`quantization`/`reasoning_effort` metadata, 95% Wilson CIs, paired McNemar p-values, 3-way failure breakdown (`illegal_or_format_failure`, `legal_blunder`, `wrong_but_reasonable`), total tokens (`in + out`), optional Stockfish cp-margin scoring, and the open-vs-closed interaction metric (`gap_closed_by_dag_pct`).

*Live 4-arm pipeline report (`N=30`, `seed=42`, Stockfish cp-margin scored, [`traces/open_vs_closed_live.json`](traces/open_vs_closed_live.json)):*

| Model | Class | `flat` | `flat_with_tools` | `dag_no_tools` | `dag` | Input Token Delta (`dag` vs `flat`) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| `google/gemini-3-flash-preview` | Closed | `19/30` (`63.3%`, CI `45.5–78.1%`) | `23/30` (`76.7%`) | `23/30` (`76.7%`, `37.7k` in) | `19/30` (`63.3%`, `39.0k` in, McNemar `p=1.0`) | **`-62.2%`** (`102.9k -> 39.0k`) |
| `qwen/qwen3.5-9b` | Open | `9/30` (`30.0%`, CI `16.7–47.9%`) | `11/30` (`36.7%`) | `6/30` (`20.0%`, `39.8k` in) | `6/30` (`20.0%`, `40.1k` in, McNemar `p=0.25`) | **`-62.6%`** (`107.2k -> 40.1k`) |

Key takeaway: on capable models (`3-Flash`), `dag` matches `flat` (`63.3% == 63.3%`) and `dag_no_tools` matches `flat_with_tools` (`76.7% == 76.7%`) at **`~62–63%` fewer input tokens** (`~57%` fewer total tokens). On weak 9B open weights (`qwen3.5-9b`), DAG saves `-62.6%` input tokens but does not rescue base chess accuracy (`20%` vs `30%`; `gap_closed_by_dag_pct = -30.0%`), triggering the rollback-to-flat rule.

## Apple-to-Apple Sequential Benchmark (`N=90`, 50/50 White & Black, Closed + OSS)

`data/past_games_sequences.json` replays `90` interleaved sequential plies (`45` White, `45` Black; `opening=8`, `tactical_middlegame=53`, `positional_middlegame=22`, `endgame=7`) from 3 recorded games (`reset_router: true` only at game start, `--no-opening-book`, Stockfish cp-margin scored):

| Model | Class | `flat` | `dag` (Model Opening + Graph) | Input Token Delta | White / Black (`dag`) | Report |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| `google/gemini-3-flash-preview` (`v5`, DAG graph+motifs, `1024` max_tok) | Closed | `37/90` (`41.1%`, `sf=64`, `332.6k` in) | **`40/90` (`44.4%`, `sf=68`, `156.0k` in)** | **`-53.1%`** | **`46.7%` / `42.2%`** | [`traces/apple_wb90_3_flash_v5_dag_graph.json`](traces/apple_wb90_3_flash_v5_dag_graph.json) |
| `google/gemini-3-flash-preview` (`v4`, escalation+forcing fix) | Closed | `40/90` (`44.4%`, `sf=66`, `332.7k` in) | `39/90` (`43.3%`, **`sf=68`**, `152.4k` in) | **`-54.2%`** | `51.1%` / `35.6%` | [`traces/apple_wb90_3_flash_v4_fixed.json`](traces/apple_wb90_3_flash_v4_fixed.json) |
| `meta-llama/llama-3.3-70b-instruct` | Open 70B | `13/90` (`14.4%`, `320.5k` in) | **`18/90` (`20.0%`, `130.4k` in)** | **`-59.3%`** | `28.9%` / `11.1%` | [`traces/apple_wb90_llama_70b.json`](traces/apple_wb90_llama_70b.json) |
| `mistralai/mistral-small-3.2-24b-instruct` | Open 24B | `12/90` (`13.3%`, `334.0k` in) | **`16/90` (`17.8%`, `127.3k` in)** | **`-61.9%`** | `28.9%` / `6.7%` | [`traces/apple_wb90_mistral_24b.json`](traces/apple_wb90_mistral_24b.json) |
| `qwen/qwen3-32b` | Open 32B | `12/90` (`13.3%`, `309.7k` in) | **`14/90` (`15.6%`, `125.4k` in)** | **`-59.5%`** | `22.2%` / `8.9%` | [`traces/apple_wb90_qwen3_32b.json`](traces/apple_wb90_qwen3_32b.json) |

**Per-Phase Breakdown (`flat` -> `dag`, `N=90` Balanced):**

| Model | `opening` (`8`) | `tactical_middlegame` (`53`) | `positional_middlegame` (`22`) | `endgame` (`7`) |
| :--- | :--- | :--- | :--- | :--- |
| `google/gemini-3-flash-preview` (`v5`) | `75.0% -> 37.5%` | `49.1% ->` **`58.5%`** | `13.6% ->` **`18.2%`** | `28.6% -> 28.6%` |
| `meta-llama/llama-3.3-70b-instruct` | `37.5% -> 37.5%` | `11.3% ->` **`18.9%`** | `13.6% ->` **`18.2%`** | `14.3% -> 14.3%` |
| `mistralai/mistral-small-3.2-24b-instruct` | `12.5% ->` **`25.0%`** | `17.0% ->` **`18.9%`** | `4.5% ->` **`13.6%`** | `14.3% -> 14.3%` |
| `qwen/qwen3-32b` | `25.0% -> 12.5%` | `15.1% ->` **`20.8%`** | `4.5% -> 4.5%` | `14.3% -> 14.3%` |

*Separate White vs Black single-move puzzles (`lichess_100_puzzles.json`, `3-Flash`, `v3` DAG graph+motifs, `1024` max_tok):* White `N=19`: `flat` `8/19` (`42.1%`, `sf=8`) vs `dag` **`9/19` (`47.4%`, `sf=9`, `-55.5%` in, [`exp_puzzles_white_v3.json`](traces/exp_puzzles_white_v3.json))**. Black `N=21`: `flat` `17/21` (`81.0%`) vs `dag` `15/21` (`71.4%`, `avg_cp_loss` `175.9` overall / `171.6` tactical, `-54.6%` in, [`exp_puzzles_black_v3.json`](traces/exp_puzzles_black_v3.json)).

*`flat` vs `flat_with_graph` vs `dag + --escalation-reasoning` (`lichess_100_puzzles.json`, `N=40`, `3-Flash`, Stockfish, [`exp_flat_graph_vs_dag_reasoning.json`](traces/exp_flat_graph_vs_dag_reasoning.json)):* `flat` (prose, no graph) `25/40` (`62.5%`, `sf=23`, `145.1k` in) vs `flat_with_graph` `27/40` (`67.5%`, `sf=25`, `150.6k` in) vs **`dag + escalation-reasoning`** **`27/40` (`67.5%`, `sf=25`, `65.9k` in, `-56.3%` vs `flat_with_graph`, `5` DAG-only wins vs `3` flat-only)**.

## Reasoning-Enabled Evaluation Across 5 Historical Models (`N=40`, Carbon Fixes)

With Carbon's 3 surgical fixes (`use_historical_motifs`/`use_middlegame_patterns`/`use_endgame_patterns` enabled, 1-ply quiet check in `_quiesce_material`, and `verified_moves`-gated `priority_rule`) and `--reasoning` enabled (`LLM_MAX_TOKENS=2048`, `lichess_100_puzzles.json`, `N=40`, `seed=42`, Stockfish cp-margin):

| Model | Class | `flat` (`--reasoning`) | `dag` (`--reasoning`) | Accuracy Delta | Input Token Delta | McNemar `p` | Report |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `google/gemini-3-flash-preview` | Closed | `29/40` (`72.5%`, `153.0k` in / `82.3k` out) | **`30/40` (`75.0%`, `88.7k` in / `191.8k` out)** | **`+2.5 pp`** | **`-42.0%`** (`+19.2%` total) | `1.000` | [`traces/reason_40_3_flash.json`](traces/reason_40_3_flash.json) |
| `deepseek/deepseek-chat` | Open | `11/40` (`27.5%`, `139.0k` in / `4.3k` out) | **`20/40` (`50.0%`, `75.4k` in / `9.7k` out)** | **`+22.5 pp`** | **`-45.8%`** (`-40.6%` total) | **`0.004`** | [`traces/reason_40_deepseek_chat.json`](traces/reason_40_deepseek_chat.json) |
| `google/gemini-2.5-flash-lite` | Closed | `10/40` (`25.0%`, `145.2k` in / `37.5k` out) | **`17/40` (`42.5%`, `85.0k` in / `90.0k` out)** | **`+17.5 pp`** | **`-41.4%`** (`-4.2%` total) | `0.092` | [`traces/reason_40_flash_lite.json`](traces/reason_40_flash_lite.json) |
| `meta-llama/llama-3.3-70b-instruct` | Open 70B | `8/40` (`20.0%`, `138.8k` in) | **`14/40` (`35.0%`, `79.3k` in)** | **`+15.0 pp`** | **`-42.9%`** | `0.180` | [`traces/reason_40_llama_70b.json`](traces/reason_40_llama_70b.json) |
| `google/gemma-3-12b-it` | Open 12B | `7/40` (`17.5%`, `145.5k` in) | **`13/40` (`32.5%`, `84.1k` in)** | **`+15.0 pp`** | **`-42.2%`** | `0.109` | [`traces/reason_40_gemma_12b.json`](traces/reason_40_gemma_12b.json) |

*Note on `--reasoning` output-token cost:* When `--reasoning` is enabled on all branches, `dag` fans out 2–3 reasoning calls per ply and uses `+73%` to `+140%` more output/reasoning tokens (`191.8k` vs `82.3k` on `3-Flash`, `+19.2%` total tokens), which increases API dollar cost on verbose reasoning models unless selective `--escalation-reasoning` is used.

**4-Arm Ablation Across OpenAI & Anthropic (`flat` vs `flat_with_tools` [no graph] vs `flat_with_graph` vs `dag`, `N=40`, `--reasoning`):**

| Model | `flat` (no graph) | `flat_with_tools` (no graph) | `flat_with_graph` | `dag` | `dag` vs `flat_with_graph` | Report |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `openai/gpt-4.1-mini` | `10/40` (`25.0%`, `137.9k` in) | `10/40` (`25.0%`, `137.9k` in) | `19/40` (`47.5%`, `144.5k` in) | **`19/40` (`47.5%`, `74.0k` in)** | Parity (`-48.8%` in) | [`traces/reason_40_gpt41_mini_4arm.json`](traces/reason_40_gpt41_mini_4arm.json) |
| `anthropic/claude-haiku-4.5` | `13/40` (`32.5%`, `201.4k` in, `7` fail) | `10/40` (`25.0%`, `212.1k` in, `9` fail) | `17/40` (`42.5%`, `205.1k` in, `6` fail) | **`18/40` (`45.0%`, `104.0k` in, `2` fail)** | **`+2.5 pp`** (`-49.3%` in) | [`traces/reason_40_haiku_45_4arm.json`](traces/reason_40_haiku_45_4arm.json) |
| `openai/gpt-4o-mini` | `12/40` (`30.0%`, `137.9k` in) | `12/40` (`30.0%`, `137.9k` in) | `15/40` (`37.5%`, `144.5k` in) | **`17/40` (`42.5%`, `74.2k` in)** | **`+5.0 pp`** (`-48.6%` in) | [`traces/reason_40_gpt4o_mini_4arm.json`](traces/reason_40_gpt4o_mini_4arm.json) |

*CLI subagent comparison (`16` pos `8W + 8B` slice):* `Gemini Neon (Medium)` `16/16` legal, `9/16` (`56.2%`) exact, **`13/16` (`81.2%`)** within 30 cp (`avg_cp_loss=11.9`; White `6/8` `16.9` cp, Black `7/8` `7.0` cp).

*Additional CLI subagent check (`Gemini Hydrogen (Medium)`, 16-pos `8W + 8B` slice):* `16/16` legal, `9/16` (`56.2%`) exact, **`12/16` (`75.0%`)** within 30 cp (`avg_cp_loss=12.4`; White `5/8` `17.9` cp, Black **`7/8` `7.0` cp**).

*Additional models on the earlier `N=85` (`65W / 20B`, `--no-opening-book`) split:* `google/gemini-2.5-flash-lite` (`19/85 -> 25/85`, `-60.9%` in, [`apple_seq_flash_lite.json`](traces/apple_seq_flash_lite.json)), `deepseek/deepseek-chat` (`24/85 -> 23/85`, `-61.2%` in, `endgame` `8.3% -> 33.3%`, [`apple_seq_deepseek_chat.json`](traces/apple_seq_deepseek_chat.json)), `google/gemma-3-12b-it` (`13/85 -> 16/85`, `-65.2%` in, [`apple_seq_gemma_12b.json`](traces/apple_seq_gemma_12b.json)), `google/gemma-3-4b-it` (`7/85 -> 10/85`, `-48.7%` in, [`apple_seq_gemma_4b.json`](traces/apple_seq_gemma_4b.json)).

**4-Arm Context Ablation (`google/gemini-3-flash-preview`, `N=85` with static book, [`traces/sequential_past_games_live.json`](traces/sequential_past_games_live.json)):** `flat` `36/85` (`42.4%`, `297.2k` in), `flat_with_tools` `35/85` (`41.2%`, `291.4k` in), `dag_no_tools` `32/85` (`37.6%`, `110.5k` in, `473.2` cp-loss in tactical middlegame), `dag` `36/85` (`42.4%`, `110.0k` in, `61` evictions, `81` handoffs).

**150-ply Live Stockfish `UCI_Elo=1500` Gauntlet (`10` games each, `google/gemini-3-flash-preview`):** `dag` (`0-0-10`, `179,689` input tokens, `0` fallbacks, [`traces/gauntlet_sf1500_150plies_dag.json`](traces/gauntlet_sf1500_150plies_dag.json)) vs `flat` (`0-0-10`, `549,802` input tokens, `1` fallback, [`traces/gauntlet_sf1500_150plies_flat.json`](traces/gauntlet_sf1500_150plies_flat.json)) — **`-67.3%` input tokens** over full 150-ply games.

## Verified Results on Disk (`Flat` vs. `DAG`)

Every row below is backed by a committed JSON report in `traces/`:

| Suite | Model | Flat (All 11 Skills) | Pruned DAG | Tokens Saved | Report |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Lichess Puzzles (`N=100`)** | `Claude Sonnet 5.5 (Med)` | `51/100` (`51%`, `344.6k` tok) | **`63/100` (`63%`, `135.1k` tok)** | **`-60.8%`** | [`traces/n100_sonnet_report.json`](traces/n100_sonnet_report.json) |
| **Lichess rating 2800+ (`N=10`)** | `Pro` | `3/10` (`30%`, `35.3k` tok) | **`6/10` (`60%`, `9.6k` tok)** | **`-72.8%`** | [`traces/gm2800_pro_report.json`](traces/gm2800_pro_report.json) |
| **Hard Ladder (`N=10`)** | `flash_lite` | `1/10` (`10%`, `405` avg tok) | **`4/10` (`40%`, `297` avg tok)** | **`-26.7%`** | [`traces/model_ladder_report.json`](traces/model_ladder_report.json) |
| **Hard Ladder (`N=10`)** | `neon_low` | `7/10` (`70%`, `405` avg tok) | `5/10` (`50%`, `297` avg tok) | **`-26.7%`** | [`traces/model_ladder_report.json`](traces/model_ladder_report.json) |
| **Hard Ladder (`N=10`)** | `neon_medium` | `6/10` (`60%`, `405` avg tok) | **`7/10` (`70%`, `297` avg tok)** | **`-26.7%`** | [`traces/model_ladder_report.json`](traces/model_ladder_report.json) |

**3-Mode Ablation (`Gemini Neon Low`, `N=10`, [`traces/three_modes_report.json`](traces/three_modes_report.json)):** `economy_fast` `4/10` (`293` avg tok, `$0.281/1k`), `balanced_dag` `3/10` (`508` avg tok, `$0.389/1k`), `deep_tactical_graph` `4/10` (`524` avg tok, `$0.397/1k`).

License: [Apache 2.0](./LICENSE) · Built & evaluated with Gemini (`Flash`, `Neon`, `Hydrogen`) and `Claude Sonnet 5.5` (N=100 comparison).

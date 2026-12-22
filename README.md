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
python -m src.replay --trace traces/dag_<run_id>.jsonl --ply 14 --skill skills/queenless_play.SKILL.md --mock
```

## Open-vs-Closed x Flat-vs-DAG Harness

`evals/open_vs_closed_eval.py` runs the full reproducible matrix in one command (`flat`, `flat_with_tools`, `dag_no_tools`, `dag`) with pinned `puzzle_set_sha256`, `serving_stack`/`quantization`/`reasoning_effort` metadata, 95% Wilson CIs, paired McNemar p-values, 3-way failure breakdown (`illegal_or_format_failure`, `legal_blunder`, `wrong_but_reasonable`), total tokens (`in + out`), optional Stockfish cp-margin scoring, and the open-vs-closed interaction metric (`gap_closed_by_dag_pct`).

*Live 4-arm pipeline report (`N=30`, `seed=42`, Stockfish cp-margin scored, [`traces/open_vs_closed_live.json`](traces/open_vs_closed_live.json)):*

| Model | Class | `flat` | `flat_with_tools` | `dag_no_tools` | `dag` | Input Token Delta (`dag` vs `flat`) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| `google/gemini-3-flash-preview` | Closed | `19/30` (`63.3%`, CI `45.5–78.1%`) | `23/30` (`76.7%`) | `23/30` (`76.7%`, `37.7k` in) | `19/30` (`63.3%`, `39.0k` in, McNemar `p=1.0`) | **`-62.2%`** (`102.9k -> 39.0k`) |
| `qwen/qwen3.5-9b` | Open | `9/30` (`30.0%`, CI `16.7–47.9%`) | `11/30` (`36.7%`) | `6/30` (`20.0%`, `39.8k` in) | `6/30` (`20.0%`, `40.1k` in, McNemar `p=0.25`) | **`-62.6%`** (`107.2k -> 40.1k`) |

Key takeaway: on capable models (`3-Flash`), `dag` matches `flat` (`63.3% == 63.3%`) and `dag_no_tools` matches `flat_with_tools` (`76.7% == 76.7%`) at **`~62–63%` fewer input tokens** (`~57%` fewer total tokens). On weak 9B open weights (`qwen3.5-9b`), DAG saves `-62.6%` input tokens but does not rescue base chess accuracy (`20%` vs `30%`; `gap_closed_by_dag_pct = -30.0%`), triggering the rollback-to-flat rule.

## Sequential Past-Game Trajectories & Context Factor (`N=85`, 3 Games, `google/gemini-3-flash-preview`)

Single-move puzzles reset the router on every position. To measure multi-step play, `TypedHandoff` propagation, and phase eviction (`opening -> middlegame -> endgame`), `data/past_games_sequences.json` replays `85` sequential plies from 3 recorded games (`reset_router: true` only at game start, `reset_router: false` across all subsequent plies) on **`google/gemini-3-flash-preview`** (Stockfish cp-margin scored, [`traces/sequential_past_games_live.json`](traces/sequential_past_games_live.json)):

| Model | Arm | Overall (`N=85`) | SF Margin | `opening` (`8`) | `tactical_middlegame` (`43`) | `positional_middlegame` (`22`) | `endgame` (`12`) | Context & Input Tokens |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `3-Flash` | `flat` (no tools) | `36/85` (`42.4%`) | `63/85` | `6/8` (`75.0%`) | `22/43` (`51.2%`) | `6/22` (`27.3%`) | `2/12` (`16.7%`) | `297.2k` in (`0` evictions, `3671` peak) |
| `3-Flash` | `flat_with_tools` | `35/85` (`41.2%`) | `65/85` | `6/8` (`75.0%`) | `23/43` (`53.5%`) | `4/22` (`18.2%`) | `2/12` (`16.7%`) | `291.4k` in (`0` evictions, `3740` peak) |
| `3-Flash` | `dag_no_tools` | `32/85` (`37.6%`) | `61/85` | `4/8` (`50.0%`) | `23/43` (`53.5%`, `473.2` cp) | `4/22` (`18.2%`) | `1/12` (`8.3%`) | `110.5k` in (`60` evictions, `818` peak) |
| `3-Flash` | **`dag` (with tools)** | **`36/85` (`42.4%`)** | **`63/85`** | `3/8` (`37.5%`) | **`24/43` (`55.8%`)** | **`6/22` (`27.3%`)** | **`3/12` (`25.0%`)** | **`110.0k` in (`-63.0%`, `61` evictions, `81` handoffs, `878` peak)** |

*Why numbers differ from the legacy rows below:* `n100_sonnet_report.json` (`51% -> 63%`) and `gm2800_pro_report.json` (`30% -> 60%`) were earlier `Sonnet` / `Pro` single-move puzzle runs predating the 4-arm harness. On `google/gemini-3-flash-preview`, DAG matches `flat` overall (`42.4% == 42.4%` on `N=85`, `63.3% == 63.3%` on `N=30`) while cutting input tokens by `-62%` to `-67%`.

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

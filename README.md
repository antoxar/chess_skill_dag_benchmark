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

`tests/test_dag_nodes.py` covers all `19/19` nodes (`8` pipeline nodes + `11` `*.SKILL.md` files) and `8/8` core edges:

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

*Note:* Open-model rows require running `open_vs_closed_eval` live against `N >= 100` uncontaminated puzzles across 3+ open and 3+ closed endpoints; no live open-model matrix is claimed yet from mock runs.

## Results (`Flat` Monolith vs. `DAG`)

- `SF1320` / `SF 1320/1800`: paired games against Stockfish calibrated to 1320 or 1800 Elo.
- `H2H 133 plies`: full 133-half-move game where `DAG` plays directly against `Flat` on the same model.

| Suite / Opponent | Model | Flat (All 11 Skills) | Pruned DAG | Tokens Saved |
| :--- | :--- | :--- | :--- | ---: |
| **Lichess Puzzles (`N=100`)** | `Claude Sonnet 5.5 (Med)` | `51/100` (`51%`, `344.6k` tok) | **`63/100` (`63%`, `135.1k` tok)** | **`-60.8%`** |
| **Lichess puzzle rating 2800+ (`N=10`)** | `Pro` | `3/10` (`30%`, `35.3k` tok) | **`6/10` (`60%`, `9.6k` tok)** | **`-72.8%`** |
| **Hard Ladder (`N=10`)** | `flash_lite` | `1/10` (`10%`, `405` avg tok) | **`4/10` (`40%`, `297` avg tok)** | **`-26.7%`** |
| **Hard Ladder (`N=10`)** | `neon_low` | `7/10` (`70%`, `405` avg tok) | `5/10` (`50%`, `297` avg tok) | **`-26.7%`** |
| **Hard Ladder (`N=10`)** | `neon_medium` | `6/10` (`60%`, `405` avg tok) | **`7/10` (`70%`, `297` avg tok)** | **`-26.7%`** |
| **Paired vs. `SF1320` (`N=10`)** | `gemini-3-flash` | `15%` (`1019 Elo`, `994k` tok) | **`30%` (`1173 Elo`, `314k` tok)** | **`-68.4%`** |
| **`H2H` (`133 plies`)** | `Gemini Hydrogen Med` | `0-1` (`229.7k` tok) | **`1-0` mate (`30.6k` tok)** | **`-86.7%`** |
| **`SF 1320/1800` (`N=8`)** | `Gemini Neon Med` | — | **`1832 Elo`** (`75%`) | — |
| **`SF 1320/1800` (`N=8`)** | `Gemini Hydrogen Med` | — | **`1761 Elo`** (`68.8%`) | — |

**3-Mode Ablation (`Gemini Neon Low`, `N=10`):** `economy_fast` `4/10` (`293` avg tok, `$0.281/1k`), `balanced_dag` `3/10` (`508` avg tok, `$0.389/1k`), `deep_tactical_graph` `4/10` (`524` avg tok, `$0.397/1k`).

License: [Apache 2.0](./LICENSE) · Built & evaluated with Gemini (`Flash`, `Neon`, `Hydrogen`) and `Claude Sonnet 5.5` (N=100 comparison).

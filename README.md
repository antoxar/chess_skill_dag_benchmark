# chess-context-pruning-benchmark

A benchmark of monolithic prompts against deterministic state computation, context pruning, and isolated context branches on chess puzzles.

Most agent systems add context. This benchmark removes it. Deterministic code computes the current state and selects the smallest relevant context for each branch. Each branch sees one focused context slice and a minimal state. Irrelevant instructions never enter the branch. Code-verified answers execute without an LLM. Reasoning runs only when branches conflict.

## Main Findings

- Deterministic tactical checks solve shallow cases: `graph-only` solves 35.0% on the mixed set and 7.5% on `1800–2500` puzzles, lifting the monolith from 31.5% to 47.8% while leaving hard calculation to the LLM.
- Context-pruned branches reach 51.0% across 10 models and use 53.3% fewer total tokens than the monolithic prompt with deterministic state.
- On held-out `1800–2500` puzzles, one pruned context slice via `router_only` reaches 31.7% at 74.6% fewer tokens, while parallel branches reach 28.3%.
- Reasoning on every branch is wasteful. Keep branches non-thinking and enable reasoning only on conflict.

## Method

Python computes board features, tactical combinations, and refuted moves before any LLM call.

A deterministic context selector then builds two or three isolated context branches. Each branch receives one focused context slice under 50 lines and a minimal state. Irrelevant context never enters the branch.

A deterministic arbiter filters refuted moves and resolves agreement. Disagreement triggers one reasoning call.

<details>
<summary>Example: opposite-colored bishops endgame (puzzle lichess_00A5m, rating 1965)</summary>

```mermaid
flowchart TD
    IN["Position lichess_00A5m: White Kc4 Bd3 vs Black Kd2 Be5<br/>FEN + minimal state"]
    IN --> PY["Deterministic Python (0 LLM tokens):<br/>phase = endgame, ocb = True, checks = none, captures = none"]

    PY -->|"Excluded (9 of 11 slices)"| PRUNED["Pruned: all opening, middlegame, queenless,<br/>single-queen, and tactics_forcing slices"]
    PY -->|"Active slice 1 (~1.4 KB)"| B1["Branch 1: endgame_conversion<br/>+ king_dist=2, ocb=True + Averbakh/Dvoretsky motif"]
    PY -->|"Active slice 2 (~1.2 KB)"| B2["Branch 2: opposite_bishops<br/>+ blockade & separated-passer checklist"]

    B1 -->|"move_1, conf"| ARB["Arbiter (0 LLM tokens):<br/>filter mate refutations → consensus / priority"]
    B2 -->|"move_2, conf"| ARB

    ARB -->|"Agreement"| OUT["Output: d3f5 + minimal state (≤240 chars)"]
    ARB -->|"Conflict"| ESC["1-Pass Reasoning Escalation"] --> OUT
```

The selector drops 9 of 11 slices and keeps only the Averbakh/Dvoretsky opposite-colored bishop motif and the two matching endgame slices (~2.6 KB total instead of ~14 KB).

</details>

## Key Results

![Exact-Match Accuracy and Token Savings](docs/accuracy_chart.svg)

### 10-Model Cohort

Forty puzzles per model with `seed=42` on [data/lichess_100_puzzles.json](data/lichess_100_puzzles.json), giving 400 decisions per arm.

| Arm | Accuracy | Total tokens vs `flat + graph` |
| :--- | :---: | :---: |
| `graph-only` | 35.0% | 0 LLM tokens |
| `flat` | 31.5% | -3.7% |
| `flat + graph` | 47.8% | baseline |
| `dag` recommended | 51.0% | -53.3% |

On the 4 reasoning-capable models, keeping branches non-thinking and escalating only on conflict preserves most of the accuracy gain while avoiding output bloat.

| Reasoning policy on 4 models | Accuracy | Total tokens vs `flat + graph` |
| :--- | :---: | :---: |
| `flat + graph` | 51.9% | baseline |
| `dag` conflict-only escalation | 55.6% | -58.7% |
| `dag` reasoning on all branches | 57.5% | -5.2% |

### Held-Out Hard Puzzles

On 40 held-out puzzles rated 1800–2500 in [data/lichess_hard_1800_2500.json](data/lichess_hard_1800_2500.json), `graph-only` solves 7.5% because shallow tactical search cannot resolve deep multi-move lines. Across three tested models totaling 120 decisions per arm, one pruned context slice matches or beats both the monolith and parallel branches while cutting tokens by three quarters.

| Arm on `1800–2500` | Accuracy | Total tokens vs `flat + graph` |
| :--- | :---: | :---: |
| `flat` | 25.0% | -6.0% |
| `flat + graph` | 30.0% | baseline |
| `router_only` | 31.7% | -74.6% |
| `dag` recommended | 28.3% | -46.6% |

In a separate 3-model ablation on the main puzzle set, executing `verified_wins` directly via `graph_auto_override` matched or beat `dag` on all three models while cutting total tokens by 67.8% to 84.0%.

### Stockfish Championship Matches

- `Gemini Carbon` scored `1.5/4` against SF 2200, estimating 2107 Elo over 40-ply adjudicated games.
- `Gemini Neon` on `HEAD DAG` scored `7.0/8` across SF 1350, 1800, 2100, and 2400, estimating 2477 Elo with checkmates at SF 2100 and SF 2400.
- `Gemini Hydrogen` scored `5.5/8` against SF 1320 and SF 1800, estimating 1761 Elo over 40-ply adjudicated games, plus `1.5/2` vs SF 1350 on `HEAD DAG`.
- `gemini-3-flash-preview` scored `3-0-21` against SF 1320–2000, estimating 1189 Elo, and `1.0/2.0` against SF 1350 over 80 plies.

## Limitations

- Chess provides a deterministic tactical graph and exact engine oracle, unlike open-ended text domains.
- The 400-decision cohort repeats the same 40 puzzles across 10 models, and `p=0.0479` on the 51.8% study arm is driven by `gemma-3-4b-it`, with `p=0.4709` without it.
- Paired statistics are not computed for the 51.0% recommended policy because its standalone trace files stored only aggregate metrics.
- The 53.3% cohort token reduction combines context pruning with disabling branch reasoning; on non-thinking runs alone, `dag` cuts total tokens by 47.4%.
- Enabling reasoning on all branches increases output tokens by 98.6% on the 4 reasoning models and caused 25 of 40 format failures on `nemotron-3.5-lightning`.
- Parallel `dag` branches make 2 to 3 calls per ply plus optional escalation instead of 1 call, affecting latency and rate limits.
- `router_only`, `graph_auto_override`, and the `1800–2500` held-out check cover 3 models at 40 puzzles on a single seed.
- Championship Elo estimates rely on 4 to 8 games per model with cutoff adjudications and wide confidence intervals.

## Principle

Specialization is not created by adding instructions. It is created by removing everything the branch does not need.

Do not give the model more context. Give each branch only the context it cannot work without.

## Reproduce & References

- Setup, CLI commands, and live runs: [docs/QUICKSTART.md](docs/QUICKSTART.md)
- Trace replay and offline debugging: [docs/DEBUGGING_A_LOST_GAME.md](docs/DEBUGGING_A_LOST_GAME.md)
- Raw results and paired stats: [traces/](traces/) and [evals/](evals/)
- Node contract tests: [tests/test_dag_nodes.py](tests/test_dag_nodes.py)
- Domain-agnostic context template: [dag-skill-builder](https://github.com/antoxar/dag-skill-builder)

## License

[Apache 2.0](LICENSE)

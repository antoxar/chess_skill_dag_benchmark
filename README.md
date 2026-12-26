# chess-skill-dag-benchmark

This benchmark tests whether deterministic state extraction, narrow skill routing, and conflict-only reasoning outperform monolithic LLM prompts on chess puzzles.

## Problem

Stuffing every instruction into one monolithic prompt or dumping RAG chunks into a shared context window forces one LLM call to arbitrate competing rules at once. That wastes input tokens on irrelevant instructions, causes format drift on smaller models, and makes it hard to isolate which rule caused a miss or replay a fix offline.

## Main Takeaway

1. Deterministic checks handle only the simplest cases: `graph-only` solves 35.0% on the mixed set and 7.5% on `1800–2500` puzzles, so the LLM still solves the hard problems.
2. Isolating context beats monolithic prompts: giving an LLM only the relevant micro-skill cuts tokens by 53% to 75% while matching or beating monolith accuracy.
3. Smaller models benefit most from removing monolith noise, while frontier models often only need single-skill routing via `router_only`.
4. A parallel DAG is not always needed and should be tested against `router_only` on your target model.
5. Keep branches non-thinking and enable reasoning only on arbiter conflict, not in every branch.

## Method

Before calling any LLM, Python extracts board features, tactical combinations, and mate refutations. A deterministic router then selects 1 to 3 short micro-skills under 50 lines each and excludes the rest from the prompt. In the multi-branch DAG, each skill runs in an isolated stateless frame, and a deterministic arbiter filters refuted moves and triggers a single reasoning escalation only when branches disagree.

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

On 40 held-out puzzles rated 1800–2500 in [data/lichess_hard_1800_2500.json](data/lichess_hard_1800_2500.json), `graph-only` solves 7.5% because shallow tactical search cannot resolve deep multi-move lines. Across three tested models totaling 120 decisions per arm, single-skill routing matches or beats both the monolith and the multi-branch DAG while cutting tokens by three quarters.

| Arm on `1800–2500` | Accuracy | Total tokens vs `flat + graph` |
| :--- | :---: | :---: |
| `flat` | 25.0% | -6.0% |
| `flat + graph` | 30.0% | baseline |
| `router_only` | 31.7% | -74.6% |
| `dag` recommended | 28.3% | -46.6% |

In a separate 3-model ablation on the main puzzle set, executing `verified_wins` directly via `graph_auto_override` matched or beat `dag` on all three models while cutting total tokens by 67.8% to 84.0%.

### Stockfish Championship Matches

- `Gemini Neon` (`HEAD DAG`) scored `7.0/8` across SF 1350, 1800, 2100, and 2400, estimating 2477 Elo with checkmates at SF 2100 and SF 2400.
- `Gemini Carbon` scored `1.5/4` against SF 2200, estimating 2107 Elo over 40-ply adjudicated games.
- `Gemini Hydrogen` scored `5.5/8` against SF 1320 and SF 1800, estimating 1761 Elo over 40-ply adjudicated games, plus `1.5/2` vs SF 1350 on `HEAD DAG`.
- `gemini-3-flash-preview` scored `3-0-21` against SF 1320–2000, estimating 1189 Elo, and `1.0/2.0` against SF 1350 over 80 plies.

## Limitations

- Chess provides a deterministic tactical graph and exact engine oracle, unlike open-ended text domains.
- The 400-decision cohort repeats the same 40 puzzles across 10 models, and `p=0.0479` on the 51.8% study arm is driven by `gemma-3-4b-it`, with `p=0.4709` without it.
- Paired statistics are not computed for the 51.0% recommended policy because its standalone trace files stored only aggregate metrics.
- The 53.3% cohort token reduction combines DAG pruning with disabling branch reasoning; on non-thinking runs alone, DAG cuts total tokens by 47.4%.
- Enabling reasoning on all branches increases output tokens by 98.6% on the 4 reasoning models and caused 25 of 40 format failures on `nemotron-3.5-lightning`.
- Multi-branch `dag` makes 2 to 3 parallel calls per ply plus optional escalation instead of 1 call, affecting latency and rate limits.
- `router_only`, `graph_auto_override`, and the `1800–2500` held-out check cover 3 models at 40 puzzles on a single seed.
- Championship Elo estimates rely on 4 to 8 games per model with cutoff adjudications and wide confidence intervals.

## Reproduce & References

- Setup, CLI commands, and live runs: [docs/QUICKSTART.md](docs/QUICKSTART.md)
- Trace replay and offline debugging: [docs/DEBUGGING_A_LOST_GAME.md](docs/DEBUGGING_A_LOST_GAME.md)
- Raw results and paired stats: [traces/](traces/) and [evals/](evals/)
- Node contract tests: [tests/test_dag_nodes.py](tests/test_dag_nodes.py)
- Domain-agnostic skill template: [dag-skill-builder](https://github.com/antoxar/dag-skill-builder)

## License

[Apache 2.0](LICENSE)

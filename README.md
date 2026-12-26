# chess-context-pruning-benchmark

An example of DAG-managed AI context on chess, comparing monolithic prompts against deterministic state extraction, context pruning, and isolated decision branches.

Instead of passing all domain rules and accumulated history into a single prompt, this harness computes board state in Python, prunes irrelevant instruction slices before any LLM call, and runs each active branch in a stateless frame with a bounded state summary.

We compare four setups: **Monolith** (all 11 instruction slices in one prompt), **Monolith + Tactical Graph** (the monolith plus deterministic board and combination checks), **Single Pruned Slice** (one relevant slice in a single LLM call), and **DAG-Managed Context** (2–3 isolated branches resolved by a deterministic arbiter, with reasoning enabled only on conflict).

## Main Findings

- **Let code handle every check it can prove.** On the mixed puzzles, code alone solves 35.0%. Giving those checks to the monolith lifts accuracy from 31.5% to 47.8%. On `1800–2500` puzzles, code alone solves 7.5%. Most hard decisions remain for the LLM.
- **Pruned branches beat the monolith on the mixed set.** Across 10 models, accuracy rises from 47.8% to 51.0% while total tokens fall by 53.3%. Smaller models gain the most: `gemma-3-4b-it` rises by 25.0 points, `gemini-2.5-flash-lite` by 10.0 points, and `gpt-4.1-mini` by 5.0 points.
- **On hard puzzles, one slice looks better than parallel branches.** Single Pruned Slice reaches 31.7% with 74.6% fewer tokens than Monolith + Tactical Graph. Parallel branches reach 28.3%. The sample is still small.
- **Save reasoning for disagreements.** Reasoning on every branch adds 1.9 points over conflict-only reasoning but increases output tokens by 98.6%.

Code decides everything it can verify.  
One pruned context handles the residual judgment.  
Parallel branches run only when validation proves they help.  
Reasoning is isolated to key conflict decisions.

## Method

DAG-Managed Context runs isolated context branches in parallel and resolves them through a deterministic arbiter.

Python computes board features, tactical combinations, and refuted moves before any LLM call. A deterministic context selector then builds two or three isolated branches, each receiving one focused context slice under 50 lines and a minimal state. The arbiter filters refuted moves, resolves agreement, and triggers one reasoning call only on disagreement.

Every slice is pinned with a `sha256` hash. Runs are logged as immutable JSONL traces and can be replayed offline with contract tests.

<details>
<summary>Example: opposite-colored bishops endgame, puzzle lichess_00A5m, rating 1965</summary>

```mermaid
flowchart TD
    IN["Position lichess_00A5m: White Kc4 Bd3 vs Black Kd2 Be5<br/>FEN + minimal state"]
    IN --> PY["Deterministic Python, 0 LLM tokens:<br/>phase = endgame, ocb = True, checks = none, captures = none"]

    PY -->|"Excluded, 9 of 11 slices"| PRUNED["Pruned: all opening, middlegame, queenless,<br/>single-queen, and tactics_forcing slices"]
    PY -->|"Active slice 1, about 1.4 KB"| B1["Branch 1: endgame_conversion<br/>king_dist=2, ocb=True, Averbakh/Dvoretsky motif"]
    PY -->|"Active slice 2, about 1.2 KB"| B2["Branch 2: opposite_bishops<br/>blockade and separated-passer checklist"]

    B1 -->|"move_1, conf"| ARB["Arbiter, 0 LLM tokens:<br/>filter mate refutations, then consensus or priority"]
    B2 -->|"move_2, conf"| ARB

    ARB -->|"Agreement"| OUT["Output: d3f5 + minimal state, at most 240 chars"]
    ARB -->|"Conflict"| ESC["One reasoning escalation"] --> OUT
```

The selector drops 9 of 11 slices and keeps only the Averbakh/Dvoretsky opposite-colored bishop motif and the two matching endgame slices. Total active context is about 2.6 KB instead of about 14 KB.

</details>

## Key Results

![Exact-Match Accuracy and Token Savings](docs/accuracy_chart.svg)

### 10-Model Cohort

Each model is evaluated on strict exact match against the ground-truth best move across 40 Lichess puzzles rated 1200–2500 (`seed=42`, no opening book) in [data/lichess_100_puzzles.json](data/lichess_100_puzzles.json), giving 400 decisions per setup. The 51.0% cohort mean spans weak/tiny models up to frontier models: under DAG-Managed Context, accuracy ranges from 35.0% (`gpt-4.1-nano`) and 42.5% (`gemma-3-4b-it`) to 60.0% (`gpt-4.1-mini`) and 80.0% (`gemini-3-flash-preview`).

| Setup | Accuracy | Total tokens vs Monolith + Tactical Graph |
| :--- | :---: | :---: |
| Tactical Graph Only, 0 LLM | 35.0% | 0 LLM tokens |
| Monolith | 31.5% | -3.7% |
| Monolith + Tactical Graph | 47.8% | baseline |
| DAG-Managed Context, conflict reasoning | 51.0% | -53.3% |

On the 4 reasoning-capable models, keeping branches non-thinking and escalating only on conflict preserves most of the accuracy gain while avoiding output bloat.

| Reasoning policy on 4 models | Accuracy | Total tokens vs Monolith + Tactical Graph |
| :--- | :---: | :---: |
| Monolith + Tactical Graph | 51.9% | baseline |
| DAG-Managed Context, conflict reasoning only | 55.6% | -58.7% |
| DAG-Managed Context, reasoning on all branches | 57.5% | -5.2% |

### Held-Out Hard Puzzles

On 40 held-out puzzles rated 1800–2500 in [data/lichess_hard_1800_2500.json](data/lichess_hard_1800_2500.json), the tactical graph alone solves 7.5% because shallow tactical search cannot resolve deep multi-move lines. Across `google/gemini-3-flash-preview`, `openai/gpt-4.1-mini`, and `google/gemma-3-4b-it` totaling 120 decisions per setup, one pruned context slice matches or beats both the monolith and parallel branches while cutting tokens by three quarters.

| Setup on `1800–2500` | Accuracy | Total tokens vs Monolith + Tactical Graph |
| :--- | :---: | :---: |
| Monolith | 25.0% | -6.0% |
| Monolith + Tactical Graph | 30.0% | baseline |
| Single Pruned Slice, 1 branch | 31.7% | -74.6% |
| DAG-Managed Context, parallel branches | 28.3% | -46.6% |

### Code-First Override Ablation

The main DAG-Managed Context result does not execute verified wins automatically.

In a separate ablation on `google/gemini-3-flash-preview`, `openai/gpt-4.1-mini`, and `google/gemma-3-4b-it` on the main puzzle set, executing code-verified wins directly before calling the DAG-Managed Context matched or beat the DAG-Managed Context alone on all three models while cutting total tokens by 67.8% to 84.0%.

### Stockfish Championship Scoreboard

| Model (DAG-Managed Context) | Opponents | Score | Notes |
| :--- | :--- | :---: | :--- |
| google/gemini-3-flash-preview | SF 1320..2000 | 3.0 / 24 | 1189 Elo; also 1.0 / 2.0 vs SF 1350 over 80 plies |
| openai/gpt-4.1-mini | SF 1350 | 0.5 / 2.0 | 1 draw, 1 loss at ply 63 |
| nvidia/nemotron-3.5-lightning | SF 1350 | 0.5 / 2.0 | 1 draw, 1 loss at ply 45 |
| deepseek/deepseek-chat | SF 1350 | 0.0 / 2.0 | 2 losses at ply 42 and ply 59 |
| meta-llama/llama-3.3-70b-instruct | SF 1350 | 0.0 / 2.0 | 2 losses at ply 28 and ply 41 |

## Limitations

- Chess provides a deterministic tactical graph and exact engine oracle, unlike open-ended text domains.
- The 400-decision cohort repeats the same 40 puzzles across 10 models, and `p=0.0479` on the 51.8% branch-reasoning study is driven by `gemma-3-4b-it`, with `p=0.4709` without it.
- Paired statistics are not computed for the 51.0% DAG-Managed Context policy because its standalone trace files stored only aggregate metrics.
- The 53.3% cohort token reduction combines context pruning with disabling branch reasoning; on non-thinking runs alone, DAG-Managed Context cuts total tokens by 47.4%.
- Enabling reasoning on all branches increases output tokens by 98.6% on the 4 reasoning models and caused 25 of 40 format failures on `nemotron-3.5-lightning`.
- Parallel DAG-Managed Context branches make 2 to 3 calls per ply plus optional escalation instead of 1 call for the Monolith, affecting latency and rate limits.
- Single Pruned Slice, Code-First Override, and the `1800–2500` held-out check cover 3 models at 40 puzzles on a single seed.
- Stockfish match checks rely on 2 to 24 games per model and are not full playing-strength ratings.

## Principle

Keep deterministic checks in code, pass each LLM call only the context required for the current state, and isolate reasoning to conflict resolution.

## Reproduce & References

- Setup, CLI commands, and live runs: [docs/QUICKSTART.md](docs/QUICKSTART.md)
- Trace replay and offline debugging: [docs/DEBUGGING_A_LOST_GAME.md](docs/DEBUGGING_A_LOST_GAME.md)
- Raw results and paired stats: [traces/](traces/) and [evals/](evals/)
- Node contract tests: [tests/test_dag_nodes.py](tests/test_dag_nodes.py)
- Domain-agnostic context template: [dag-skill-builder](https://github.com/antoxar/dag-skill-builder)

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

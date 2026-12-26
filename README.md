# chess-context-pruning-benchmark

An example of DAG-managed AI context on chess, comparing monolithic prompts against deterministic state extraction, context pruning, and isolated decision branches.

Instead of passing all domain rules and accumulated history into a single prompt, this harness computes board state in Python, prunes irrelevant instruction slices before any LLM call, and runs each active branch in a stateless frame with a bounded state summary.

We compare four setups (chart and CLI names in parentheses): **Monolith** (`flat`, all 11 instruction slices in one prompt), **Monolith + Tactical Graph** (`flat_with_graph` / `flat + graph`, adding deterministic board and combination checks), **Single Pruned Slice** (`router_only`, one relevant slice in a single LLM call), and **DAG-Managed Context** (`dag`, 2–3 isolated branches resolved by a deterministic arbiter, with reasoning enabled only on conflict for reasoning-capable models).

## Main Findings

- **Let code handle every check it can prove.** On the mixed `1200–2500` puzzles, deterministic code alone (`graph-only`) solves 35.0% (14/40; 15 triggered). Giving those checks to the monolith lifts accuracy from 31.5% to 47.8%. On `1800–2500` puzzles, code alone solves 7.5% (3/40). Most hard decisions remain for the LLM.
- **Pruned branches improve aggregate accuracy and cut tokens vs Monolith + Tactical Graph on the mixed set.** Across 10 models (`N=400` decisions/setup), accuracy moves from 47.8% to 51.0% (+3.2 pp; +0.8 pp without `gemma-3-4b-it`, not significance-tested) while total tokens fall 53.3%. Gains are uneven: `gemma-3-4b-it` +25.0 pp, `gemini-2.5-flash-lite` +10.0 pp, and `gpt-4.1-mini` +5.0 pp, while `gpt-4.1-nano` drops -12.5 pp and `deepseek-chat` -2.5 pp.
- **On hard `1800–2500` puzzles, one slice looks better than parallel branches.** Single Pruned Slice reaches 31.7% (38/120) with 74.6% fewer tokens than Monolith + Tactical Graph (30.0%, 36/120); parallel branches reach 28.3% (34/120). Margins are only 2–4 decisions across 3 models.
- **Save reasoning for disagreements.** Reasoning on every branch adds 1.9 points (+3/160 decisions) over conflict-only reasoning but raises output tokens by 98.6% vs Monolith + Tactical Graph (+686.0%, 7.9× vs conflict-only).

Code decides everything it can verify.  
One pruned context handles the residual judgment.  
Parallel branches run only when validation proves they help.  
Reasoning is isolated to key conflict decisions.

## Method

DAG-Managed Context runs isolated context branches in parallel and resolves them through a deterministic arbiter.

Python computes board features, tactical combinations, and forced-mate refutations before any LLM call. A deterministic context selector then builds two or three isolated branches, each receiving one focused context slice under 50 lines and a minimal state. The arbiter hard-filters moves allowing forced mate, resolves agreement (and deterministic priority/confidence rules), and triggers one reasoning call only on remaining disagreement.

Every slice is pinned with a `sha256` hash. Runs are logged as immutable JSONL traces and can be replayed offline with contract tests.

<details>
<summary>Example: opposite-colored bishops endgame, puzzle lichess_00A5m, rating 1965</summary>

```mermaid
flowchart TD
    IN["Position lichess_00A5m: White Kc4 Bd3 + 4 pawns vs Black Kd2 Be5 + 4 pawns<br/>FEN + minimal state"]
    IN --> PY["Deterministic Python, 0 LLM tokens:<br/>phase = endgame, ocb = True, checks = none, captures = none"]

    PY -->|"Excluded, 9 of 11 slices"| PRUNED["Pruned: all opening, middlegame, queenless,<br/>single-queen, and tactics_forcing slices"]
    PY -->|"Active slice 1, ~1.45 KB"| B1["Branch 1: endgame_conversion<br/>king_dist=2, ocb=True, Averbakh/Dvoretsky motif"]
    PY -->|"Active slice 2, ~1.23 KB"| B2["Branch 2: opposite_bishops<br/>blockade and separated-passer checklist"]

    B1 -->|"move_1, conf"| ARB["Arbiter, 0 LLM tokens:<br/>filter mate refutations, then consensus or priority"]
    B2 -->|"move_2, conf"| ARB

    ARB -->|"Agreement"| OUT["Output: d3f5 + minimal state, at most 240 chars"]
    ARB -->|"Conflict (logged path)"| ESC["One reasoning escalation"] --> OUT
```

The selector drops 9 of 11 slices, keeps the two matching endgame slices (`endgame_conversion`, `opposite_bishops`), and attaches the Averbakh/Dvoretsky opposite-colored bishop motif from `historical_patterns.json`. Active slice text is ~2.7 KB (2,680 B) instead of ~14.1 KB (14,053 B). Note: this example is from `traces/exp_flat_graph_vs_dag_reasoning.json` (not the `seed=42` cohort sample).

</details>

## Key Results

![Exact-Match Accuracy and Token Savings](docs/accuracy_chart.svg)

### 10-Model Cohort

Each of 10 OpenRouter-served models is scored by strict exact UCI move match on 40 puzzles sampled (`seed=42`, rated 1229–2464, no opening book) from [data/lichess_100_puzzles.json](data/lichess_100_puzzles.json) (`N=400` decisions/setup). The chart above shows why the 10-model average is 51.0%: small models diverge sharply (`gemma-3-4b-it` jumps from 17.5% to 42.5%, while `gpt-4.1-nano` drops from 47.5% to 35.0%), and stronger models reach 60.0% (`gpt-4.1-mini`) and 80.0% (`gemini-3-flash-preview`).

| Setup | Accuracy | Total tokens vs Monolith + Tactical Graph |
| :--- | :---: | :---: |
| Tactical Graph Only, 0 LLM | 35.0% (14/40) | 0 LLM tokens |
| Monolith | 31.5% (126/400) | -3.7% |
| Monolith + Tactical Graph | 47.8% (191/400) | baseline |
| DAG-Managed Context, conflict reasoning on 4 models | 51.0% (204/400) | -53.3% |

On the 4 reasoning-capable models (`gemini-3-flash-preview`, `gemini-2.5-flash-lite`, `claude-haiku-4.5`, `nemotron-3.5-lightning`; `N=160` decisions/policy), escalating only on conflict preserves most of the accuracy gain while avoiding output bloat. Note: `nemotron-3.5-lightning` ran with `reasoning_effort="none"` in the all-branches row; on the 3 models with branch thinking active (`N=120`), all-branch reasoning reaches 60.8% (+2.7% total, +99.0% output vs baseline; 13.9× output vs conflict-only at 59.2%).

| Reasoning policy on 4 models (`N=160`) | Accuracy | Total tokens vs Monolith + Tactical Graph |
| :--- | :---: | :---: |
| Monolith + Tactical Graph | 51.9% (83/160) | baseline |
| DAG-Managed Context, conflict reasoning only | 55.6% (89/160) | -58.7% |
| DAG-Managed Context, reasoning on all branches | 57.5% (92/160) | -5.2% |

### Held-Out Hard Puzzles

On 40 held-out puzzles rated 1800–2500 in [data/lichess_hard_1800_2500.json](data/lichess_hard_1800_2500.json) (0 overlap with `lichess_100_puzzles.json`), the tactical graph alone solves 7.5% because shallow tactical search cannot resolve deep multi-move lines. Across `google/gemini-3-flash-preview`, `openai/gpt-4.1-mini`, and `google/gemma-3-4b-it` (`reasoning_effort="none"` on all 3; `N=120` decisions/setup), one pruned context slice matches or beats both the monolith and parallel branches while cutting tokens by three quarters.

| Setup on `1800–2500` | Accuracy | Total tokens vs Monolith + Tactical Graph |
| :--- | :---: | :---: |
| Tactical Graph Only, 0 LLM | 7.5% (3/40) | 0 LLM tokens |
| Monolith | 25.0% (30/120) | -6.0% |
| Monolith + Tactical Graph | 30.0% (36/120) | baseline |
| Single Pruned Slice, 1 branch | 31.7% (38/120) | -74.6% |
| DAG-Managed Context, parallel branches | 28.3% (34/120) | -46.6% |

### Code-First Override Ablation

The main DAG-Managed Context result does not execute verified wins automatically.

In a separate non-thinking ablation (`traces/ablation_40_*.json`) on `google/gemini-3-flash-preview`, `openai/gpt-4.1-mini`, and `google/gemma-3-4b-it` over the same 40-puzzle sample, executing code-verified wins directly before calling DAG-Managed Context matched or beat standalone DAG-Managed Context cross-run (`32/40` vs `32/40`, `24/40` vs `24/40`, `19/40` vs `17/40`), cutting total tokens by 40.4%–44.6% vs DAG-Managed Context and 67.8%–84.0% vs Monolith + Tactical Graph (the 84.0% drop on `gemini-3-flash-preview` also reflects disabling reasoning relative to its thinking baseline). Inside the same run, Single Pruned Slice beat override on `gemini-3-flash-preview` (`33/40`, 37.6k tokens vs `32/40`, 46.3k) while trailing on `gpt-4.1-mini` (`18/40` vs `24/40`) and `gemma-3-4b-it` (`10/40` vs `19/40`).

### Stockfish Match Smoke Checks

Exploratory matches (`max 80 plies` for `SF 1350`, conflict escalation on `gemini-3-flash-preview` only, no Monolith baseline, logs not archived in `traces/`):

| Model (DAG-Managed Context) | Opponents | Score | Notes |
| :--- | :--- | :---: | :--- |
| google/gemini-3-flash-preview | SF 1320..2000 | 3.0 / 24 | 3-0-21, 1189 Elo (95% CI: 336..1409); 1.0 / 2.0 vs SF 1350 (2 draws) |
| openai/gpt-4.1-mini | SF 1350 | 0.5 / 2.0 | 1 draw, 1 loss at ply 63 |
| nvidia/nemotron-3.5-lightning | SF 1350 | 0.5 / 2.0 | 1 draw, 1 loss at ply 45 |
| deepseek/deepseek-chat | SF 1350 | 0.0 / 2.0 | 2 losses at ply 42 and ply 59 |
| meta-llama/llama-3.3-70b-instruct | SF 1350 | 0.0 / 2.0 | 2 losses at ply 28 and ply 41 |

## Limitations

- Chess provides a deterministic tactical graph and exact engine oracle, unlike open-ended text domains.
- The 400-decision cohort repeats the same 40 puzzles across 10 models. In `evals/paired_stats.py` comparing all-branch-reasoning DAG (51.8%, 207/400, -26.3% tokens) vs Monolith + Tactical Graph (47.8%, 191/400), exact two-sided McNemar `p=0.0479` (37 vs 21 discordant pairs) is driven by `gemma-3-4b-it` (10 vs 0); without it, `p=0.4709` (27 vs 21, `N=360`).
- Paired statistics are not computed for the 51.0% DAG-Managed Context policy because its standalone `esc_reason_40_*_dag.json` files stored only aggregate metrics (the 6 non-escalation models have per-puzzle data in `reason_40_*_3arm.json`).
- The 53.3% cohort token reduction combines context pruning with disabling branch reasoning; across the 7 non-thinking 3-arm runs alone (`N=280`, including `nemotron-3.5-lightning`), total tokens drop 47.4% (-49.7% input, +42.8% output).
- Enabling reasoning on all branches raises output tokens by 98.6% vs Monolith + Tactical Graph (+686.0% vs conflict-only) and, in an archived `max_tokens=1024` run not included in `traces/`, caused 25 of 40 format failures on `nemotron-3.5-lightning`.
- Parallel DAG-Managed Context branches make 2 to 3 calls per ply plus optional escalation instead of 1 call for the Monolith, affecting latency and rate limits.
- Single Pruned Slice, Code-First Override, and the `1800–2500` held-out check cover 3 models at 40 puzzles on a single seed.
- Stockfish match checks rely on 2 to 24 games per model with no archived trace files or Monolith baseline.

## Principle

Keep deterministic checks in code, pass each LLM call only the context required for the current state, use the simplest pruned context that validates, and isolate reasoning to conflict resolution.

## Reproduce & References

- Setup, CLI commands, and live runs: [docs/QUICKSTART.md](docs/QUICKSTART.md) (3-arm CLI; see `evals/open_vs_closed_eval.py` flags for conflict-only and ablations)
- Trace replay and offline debugging: [docs/DEBUGGING_A_LOST_GAME.md](docs/DEBUGGING_A_LOST_GAME.md)
- Raw results and paired stats: [traces/](traces/) and [evals/](evals/)
- Node contract tests: [tests/test_dag_nodes.py](tests/test_dag_nodes.py)
- Domain-agnostic context template: [dag-skill-builder](https://github.com/antoxar/dag-skill-builder)

## License

[Apache 2.0](LICENSE) — *Personal research project; views and benchmarks are my own and not affiliated with any employer.*

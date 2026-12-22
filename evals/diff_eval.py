"""Differential evaluation CLI comparing flat all-skills baseline vs feature-gated DAG."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.metrics import compute_metrics
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client
from src.trace import find_all_divergences, find_first_divergence


def _fmt_val(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.4f}" if abs(val) < 1.0 and val != 0.0 else f"{val:.2f}"
    return str(val)


def _fmt_delta(flat_val: Any, dag_val: Any) -> str:
    if flat_val is None or dag_val is None:
        return "n/a"
    diff = float(dag_val) - float(flat_val)
    if isinstance(flat_val, int) and isinstance(dag_val, int):
        return f"{int(diff):+d}"
    return f"{diff:+.4f}" if abs(diff) < 1.0 and diff != 0.0 else f"{diff:+.2f}"


def _print_comparison_table(flat_m: dict[str, Any], dag_m: dict[str, Any]) -> None:
    keys = [
        "legal_first_try_rate",
        "avg_tokens_in_total",
        "peak_tokens_in_branch",
        "avg_wall_clock_ms",
        "escalation_rate",
        "book_hit_rate",
        "router_error_rate",
        "skill_failure_rate",
    ]
    print("| Metric | Flat | DAG | Delta (DAG - Flat) |")
    print("| :--- | ---: | ---: | ---: |")
    for key in keys:
        fv = flat_m.get(key)
        dv = dag_m.get(key)
        print(f"| {key} | {_fmt_val(fv)} | {_fmt_val(dv)} | {_fmt_delta(fv, dv)} |")


def run_diff_eval(
    positions_path: str | Path,
    mock: bool | None = None,
    traces_dir: str | Path = "traces",
    skills_dir: str | Path = "skills",
    opening_book_path: str | Path = "data/opening_book.json",
    limit: int | None = None,
) -> dict[str, Any]:
    positions = json.loads(Path(positions_path).read_text(encoding="utf-8"))
    if limit is not None:
        positions = positions[:limit]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    traces_root = Path(traces_dir)
    traces_root.mkdir(parents=True, exist_ok=True)
    flat_trace_path = traces_root / f"flat_{run_id}.jsonl"
    dag_trace_path = traces_root / f"dag_{run_id}.jsonl"

    config = LLMConfig.from_env(mock_override=mock)

    flat_runner = DAGRunner(
        router=Router(skills_dir, opening_book_path),
        client=build_llm_client(config),
        config=config,
    )
    flat_trace = flat_runner.run_positions(
        positions,
        mode="flat",
        trace_path=flat_trace_path,
        run_id=f"flat_{run_id}",
    )

    dag_runner = DAGRunner(
        router=Router(skills_dir, opening_book_path),
        client=build_llm_client(config),
        config=config,
    )
    dag_trace = dag_runner.run_positions(
        positions,
        mode="dag",
        trace_path=dag_trace_path,
        run_id=f"dag_{run_id}",
    )

    flat_metrics = compute_metrics(flat_trace, positions)
    dag_metrics = compute_metrics(dag_trace, positions)
    # Compare selected_move only across flat vs dag (active_branches/handoff always differ by design).
    flat_moves_only = [{"ply": r.get("ply"), "position_id": r.get("position_id"), "selected_move": r.get("selected_move")} for r in flat_trace]
    dag_moves_only = [{"ply": r.get("ply"), "position_id": r.get("position_id"), "selected_move": r.get("selected_move")} for r in dag_trace]
    first_div = find_first_divergence(flat_moves_only, dag_moves_only)
    all_divs = find_all_divergences(flat_moves_only, dag_moves_only)

    print(f"Mode: {'mock' if config.mock else f'live ({config.model})'}")
    print(f"Flat trace: {flat_trace_path}")
    print(f"DAG trace:  {dag_trace_path}\n")
    _print_comparison_table(flat_metrics, dag_metrics)

    print("\nArbiter reasons (DAG):")
    reasons: dict[str, int] = {}
    for rec in dag_trace:
        reason = str((rec.get("arbiter") or {}).get("reason", "unknown"))
        reasons[reason] = reasons.get(reason, 0) + 1
    for reason, count in sorted(reasons.items()):
        print(f"  - {reason}: {count}")

    first_ply = first_div.get("ply") if first_div else None
    print(f"\nfirst_divergence_ply: {first_ply}")
    print(f"total_divergences: {len(all_divs)}")
    for div in all_divs:
        a_move = div.get("a", {}).get("selected_move")
        b_move = div.get("b", {}).get("selected_move")
        print(
            f"  - ply={div['ply']} ({div['position_id']}): "
            f"fields={div['fields']} flat_move={a_move} dag_move={b_move}"
        )

    return {
        "flat_trace_path": str(flat_trace_path),
        "dag_trace_path": str(dag_trace_path),
        "flat_metrics": flat_metrics,
        "dag_metrics": dag_metrics,
        "first_divergence_ply": first_ply,
        "divergences": all_divs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run flat vs DAG differential evaluation and write JSONL traces."
    )
    parser.add_argument(
        "--positions",
        default="data/positions.json",
        help="Path to labeled positions JSON.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force deterministic offline mock LLM mode.",
    )
    parser.add_argument(
        "--traces-dir",
        default="traces",
        help="Directory where JSONL traces will be written.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of positions to evaluate (useful for free-tier rate limits).",
    )
    args = parser.parse_args(argv)

    run_diff_eval(
        positions_path=args.positions,
        mock=True if args.mock else None,
        traces_dir=args.traces_dir,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

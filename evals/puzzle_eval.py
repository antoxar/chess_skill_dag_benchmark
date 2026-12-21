"""4-way chess puzzle benchmark comparing no_skill, single_tactics, flat (11 skills), and DAG."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.metrics import compute_metrics
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client
from src.trace import TraceWriter


def _run_mode_on_puzzles(
    puzzles: list[dict[str, Any]],
    mode: str,
    config: LLMConfig,
    trace_path: Path,
    run_id: str,
    skills_dir: str | Path = "skills",
    opening_book_path: str | Path = "data/opening_book.json",
) -> list[dict[str, Any]]:
    router = Router(skills_dir, opening_book_path)
    runner = DAGRunner(router=router, client=build_llm_client(config), config=config)
    records: list[dict[str, Any]] = []

    with TraceWriter(trace_path) as writer:
        for p in puzzles:
            router.reset()
            fen = str(p["fen"])
            ply = int(p["ply"])
            pos_id = str(p["id"])

            if mode == "dag":
                rec, _ = runner.run_dag_step(
                    fen=fen,
                    ply=ply,
                    move_history=None,
                    handoff_in=None,
                    position_id=pos_id,
                )
            elif mode == "flat":
                rec, _ = runner.run_flat_step(
                    fen=fen,
                    ply=ply,
                    handoff_in=None,
                    position_id=pos_id,
                )
            elif mode == "single_tactics":
                rec, _ = runner.run_custom_skill_step(
                    fen=fen,
                    ply=ply,
                    skill_ids=["tactics_forcing"],
                    mode_label="single_tactics",
                    handoff_in=None,
                    position_id=pos_id,
                )
            elif mode == "no_skill":
                rec, _ = runner.run_custom_skill_step(
                    fen=fen,
                    ply=ply,
                    skill_ids=[],
                    mode_label="no_skill",
                    handoff_in=None,
                    position_id=pos_id,
                )
            else:
                raise ValueError(f"Unsupported mode: {mode!r}")

            rec["run_id"] = run_id
            records.append(rec)
            writer.write(rec)

    return records


def run_puzzle_eval(
    puzzles_path: str | Path = "data/lichess_puzzles.json",
    modes: list[str] | None = None,
    limit: int | None = None,
    mock: bool | None = None,
    traces_dir: str | Path = "traces",
) -> dict[str, Any]:
    puzzles = json.loads(Path(puzzles_path).read_text(encoding="utf-8"))
    if limit is not None:
        puzzles = puzzles[:limit]
    modes = modes or ["no_skill", "single_tactics", "flat", "dag"]

    config = LLMConfig.from_env(mock_override=mock)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    traces_root = Path(traces_dir)
    traces_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[dict[str, Any]]] = {}
    metrics_by_mode: dict[str, dict[str, Any]] = {}

    for mode in modes:
        trace_path = traces_root / f"puzzles_{mode}_{run_id}.jsonl"
        recs = _run_mode_on_puzzles(
            puzzles=puzzles,
            mode=mode,
            config=config,
            trace_path=trace_path,
            run_id=f"puzzles_{mode}_{run_id}",
        )
        results[mode] = recs
        metrics_by_mode[mode] = compute_metrics(recs, puzzles)

    print(
        f"Mode: {'mock' if config.mock else config.model} | "
        f"Puzzles: {len(puzzles)} | run_id: {run_id}"
    )
    print(
        "| Mode | Acc (ok/n) | Legal 1st | Avg Tok In | Peak Tok | Total Tok In | Total Tok Out | Avg ms |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode in modes:
        m = metrics_by_mode[mode]
        acc_str = f"{(m['puzzle_accuracy'] or 0.0)*100:.1f}% ({m['puzzle_correct']}/{m['puzzle_total']})"
        print(
            f"| {mode} | {acc_str} | {m['legal_first_try_rate']:.2f} | "
            f"{m['avg_tokens_in_total']:.0f} | {m['peak_tokens_in_branch']} | "
            f"{m['total_tokens_in']} | {m['total_tokens_out']} | {m['avg_wall_clock_ms']:.0f} |"
        )

    header = ["Puzzle", "Rtg", "Bucket", "GT"] + modes
    print("\n| " + " | ".join(header) + " |")
    print("| " + " | ".join(["---"] * len(header)) + " |")
    for i, p in enumerate(puzzles):
        gt = p["ground_truth_best_uci"]
        row = [str(p.get("puzzle_id", p["id"])), str(p.get("rating", "")), str(p.get("bucket", "")), gt]
        for mode in modes:
            mv = results[mode][i]["selected_move"]
            row.append(f"{mv}*" if mv == gt else mv)
        print("| " + " | ".join(row) + " |")

    return {"run_id": run_id, "metrics": metrics_by_mode}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark skill setups on Lichess puzzles.")
    parser.add_argument("--puzzles", default="data/lichess_puzzles.json")
    parser.add_argument("--modes", default="no_skill,single_tactics,flat,dag")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--traces-dir", default="traces")
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    run_puzzle_eval(
        puzzles_path=args.puzzles,
        modes=modes,
        limit=args.limit,
        mock=True if args.mock else None,
        traces_dir=args.traces_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Model-agnostic template ablation CLI comparing DAG, Cascade-DAG, and Flat modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import chess

from evals.pipeline_eval import load_eval_modes
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client


def evaluate_template(
    template_name: str,
    positions: list[dict[str, Any]],
    config: LLMConfig,
    modes: dict[str, Any],
) -> dict[str, Any]:
    """Run a single template mode over all positions and return aggregate metrics."""
    router = Router("skills", "data/opening_book.json")
    client = build_llm_client(config)

    if template_name == "flat":
        runner = DAGRunner(router=router, client=client, config=config)
    elif template_name == "dag_full":
        runner = DAGRunner(router=router, client=client, config=config, stage_configs=modes["deep_tactical_graph"])
    elif template_name == "dag_cascade":
        runner = DAGRunner(router=router, client=client, config=config, stage_configs=modes["balanced_dag"])
    elif template_name == "economy_fast":
        runner = DAGRunner(router=router, client=client, config=config, stage_configs=modes["economy_fast"])
    else:
        raise ValueError(f"Unknown template: {template_name!r}")

    correct = 0
    gt_total = 0
    legal_first = 0
    early_exits = 0
    tokens_in = 0
    wall_ms = 0.0
    fallbacks = 0
    handoff = None

    for pos in positions:
        if pos.get("reset_router", True):
            runner.router.reset()
            handoff = None

        fen = pos["fen"]
        ply = int(pos.get("ply", chess.Board(fen).ply()))
        pid = str(pos.get("id", f"pos_{ply}"))

        if template_name == "flat":
            rec, handoff = runner.run_flat_step(fen=fen, ply=ply, handoff_in=handoff, position_id=pid)
        else:
            rec, handoff = runner.run_dag_step(
                fen=fen,
                ply=ply,
                move_history=pos.get("move_history", []),
                handoff_in=handoff,
                position_id=pid,
            )

        gt = pos.get("ground_truth_best_uci")
        if gt:
            gt_total += 1
            if rec.get("selected_move") == gt:
                correct += 1
        if rec.get("legal_on_first_try"):
            legal_first += 1
        if rec.get("cascade_early_exit"):
            early_exits += 1
        if rec.get("fallback_used"):
            fallbacks += 1
        tokens_in += int(rec.get("tokens_in_total", 0))
        wall_ms += float(rec.get("wall_clock_ms", 0.0))

    n = max(1, len(positions))
    return {
        "template": template_name,
        "positions": len(positions),
        "accuracy_pct": round(100.0 * correct / gt_total, 1) if gt_total else None,
        "legal_first_pct": round(100.0 * legal_first / n, 1),
        "early_exit_pct": round(100.0 * early_exits / n, 1),
        "avg_tokens_in": round(tokens_in / n, 1),
        "total_tokens_in": tokens_in,
        "fallbacks": fallbacks,
        "avg_ms": round(wall_ms / n, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare DAG/Cascade/Flat prompt templates on any model.")
    parser.add_argument("--positions", default="data/positions.json")
    parser.add_argument("--limit", type=int, default=0, help="Optional max positions (0 = all)")
    parser.add_argument("--templates", default="economy_fast,dag_cascade,dag_full,flat")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)

    positions = json.loads(Path(args.positions).read_text(encoding="utf-8"))
    if args.limit > 0:
        positions = positions[: args.limit]

    config = LLMConfig.from_env(mock_override=True if args.mock else None)
    modes = load_eval_modes("configs/eval_modes.json")
    templates = [t.strip() for t in args.templates.split(",") if t.strip()]

    results = [evaluate_template(t, positions, config, modes) for t in templates]
    print(f"Model: {config.model} | Mock: {config.mock} | Dataset: {args.positions} (N={len(positions)})")
    for r in results:
        acc = f"{r['accuracy_pct']}%" if r["accuracy_pct"] is not None else "n/a"
        print(
            f"- {r['template']:12s} | acc={acc:5s} | legal={r['legal_first_pct']:5.1f}% "
            f"| early_exit={r['early_exit_pct']:5.1f}% | avg_tok={r['avg_tokens_in']:6.1f} "
            f"| fb={r['fallbacks']} | {r['avg_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

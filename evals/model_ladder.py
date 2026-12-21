"""Grade and compare a model-size ladder (Flat vs DAG) on hard Lichess puzzles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess

from evals.metrics import compute_metrics

# Reference pricing ($ per 1M tokens: input, output)
REF_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "flash_lite": (0.10, 0.40),
    "flash": (0.30, 2.50),
    "neon_low": (0.50, 3.00),
    "neon_medium": (1.25, 10.00),
}


def grade_predictions(
    puzzles: list[dict[str, Any]],
    preds: dict[str, dict[str, Any]],
    mode: str,
    total_tokens_in: int,
    total_tokens_out: int,
) -> dict[str, Any]:
    n = len(puzzles)
    per_in = total_tokens_in // max(1, n)
    per_out = total_tokens_out // max(1, n)
    trace: list[dict[str, Any]] = []
    for p in puzzles:
        pid = str(p["puzzle_id"])
        pred = preds.get(pid) or {}
        mv = str(pred.get("move", "")).strip()
        board = chess.Board(p["fen"])
        is_legal = False
        try:
            is_legal = chess.Move.from_uci(mv) in board.legal_moves
        except ValueError:
            is_legal = False
        trace.append(
            {
                "mode": mode,
                "position_id": p["id"],
                "ply": p["ply"],
                "selected_move": mv,
                "legal_on_first_try": is_legal,
                "fallback_used": not is_legal,
                "tokens_in_total": per_in,
                "tokens_out_total": per_out,
                "peak_tokens_in_branch": per_in,
                "wall_clock_ms": 0.0,
            }
        )
    return compute_metrics(trace, puzzles)


def estimate_cost_per_1k(
    tier: str,
    avg_tokens_in: float,
    avg_tokens_out: float,
) -> float:
    pin, pout = REF_PRICING_PER_1M.get(tier, (0.30, 2.50))
    return round((avg_tokens_in * 1000 / 1e6) * pin + (avg_tokens_out * 1000 / 1e6) * pout, 3)


def evaluate_ladder(
    puzzles_path: str | Path,
    results: dict[str, dict[str, dict[str, Any]]],
    flat_tokens_in: int,
    dag_tokens_in: int,
    est_tokens_out: int = 450,
    output_path: str | Path = "traces/model_ladder_report.json",
) -> dict[str, Any]:
    puzzles = json.loads(Path(puzzles_path).read_text(encoding="utf-8"))
    report_rows: list[dict[str, Any]] = []

    for tier in ["flash_lite", "flash", "neon_low", "neon_medium"]:
        tier_data = results.get(tier)
        if not tier_data:
            continue
        flat_m = grade_predictions(puzzles, tier_data["flat"], "flat", flat_tokens_in, est_tokens_out)
        dag_m = grade_predictions(puzzles, tier_data["dag"], "dag", dag_tokens_in, est_tokens_out)
        flat_fb = int(round(flat_m["fallback_rate"] * len(puzzles)))
        dag_fb = int(round(dag_m["fallback_rate"] * len(puzzles)))
        flat_cost = estimate_cost_per_1k(tier, flat_m["avg_tokens_in_total"], flat_m["avg_tokens_out_total"])
        dag_cost = estimate_cost_per_1k(tier, dag_m["avg_tokens_in_total"], dag_m["avg_tokens_out_total"])
        tok_saved_pct = round((1.0 - dag_tokens_in / flat_tokens_in) * 100.0, 1)
        report_rows.append(
            {
                "tier": tier,
                "flat": flat_m,
                "dag": dag_m,
                "flat_fallback_count": flat_fb,
                "dag_fallback_count": dag_fb,
                "flat_cost_per_1k": flat_cost,
                "dag_cost_per_1k": dag_cost,
                "tok_saved_pct": tok_saved_pct,
            }
        )

    # Identify minimum viable model: cheapest tier with >= 50% hard accuracy, 100% legal, DAG >= Flat.
    mvm = None
    for row in report_rows:
        dag_acc = row["dag"]["puzzle_accuracy"] or 0.0
        flat_acc = row["flat"]["puzzle_accuracy"] or 0.0
        if dag_acc >= 0.5 and row["dag"]["legal_first_try_rate"] == 1.0 and dag_acc >= flat_acc:
            mvm = row["tier"]
            break

    payload = {
        "puzzles_count": len(puzzles),
        "flat_tokens_in_batch": flat_tokens_in,
        "dag_tokens_in_batch": dag_tokens_in,
        "minimum_viable_model": mvm,
        "rows": report_rows,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload

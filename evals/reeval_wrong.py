"""Pass-2 re-evaluation loop for wrong or illegal-fallback puzzle solutions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import chess

from evals.model_ladder import estimate_cost_per_1k
from src.features import format_board_summary
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client
from src.trace import load_trace


def find_uncertain_puzzles(
    puzzles: list[dict[str, Any]],
    trace: list[dict[str, Any]],
    low_confidence_threshold: float = 0.70,
    min_gap_threshold: float = 0.10,
) -> list[dict[str, Any]]:
    """Observable (oracle-free) trigger for Pass-2 re-eval: fallback, escalation, or low confidence/gap."""
    puzzle_by_id = {str(p.get("id", "")): p for p in puzzles}
    flagged: list[dict[str, Any]] = []
    for rec in trace:
        pos_id = str(rec.get("position_id", ""))
        p = puzzle_by_id.get(pos_id)
        if p is None:
            continue
        pid = str(p.get("puzzle_id") or pos_id.removeprefix("lichess_"))
        branches = rec.get("branch_results") or []
        confs = sorted((float(b.get("confidence", 0.0)) for b in branches), reverse=True)
        top_conf = confs[0] if confs else 0.0
        gap = (confs[0] - confs[1]) if len(confs) >= 2 else 1.0

        reason = None
        if rec.get("fallback_used") or not rec.get("legal_on_first_try", True):
            reason = "illegal_fallback"
        elif rec.get("escalation_triggered"):
            reason = "arbiter_escalation"
        elif top_conf < low_confidence_threshold or gap < min_gap_threshold:
            reason = "low_confidence_or_gap"

        if reason is not None:
            flagged.append(
                {
                    "puzzle": p,
                    "puzzle_id": pid,
                    "failed_move": str(rec.get("selected_move", "")),
                    "reason": reason,
                }
            )
    return flagged


def find_failed_puzzles(
    puzzles: list[dict[str, Any]],
    preds_or_trace: dict[str, dict[str, Any]] | list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return puzzles that either triggered fallback/illegal move or missed ground truth."""
    pred_map: dict[str, dict[str, Any]] = {}
    if isinstance(preds_or_trace, list):
        for rec in preds_or_trace:
            pid = str(rec.get("position_id", "")).removeprefix("lichess_")
            pred_map[pid] = {
                "move": str(rec.get("selected_move", "")),
                "fallback_used": bool(rec.get("fallback_used", False)),
            }
    else:
        for k, v in preds_or_trace.items():
            pid = str(k).removeprefix("lichess_")
            pred_map[pid] = dict(v)

    failed: list[dict[str, Any]] = []
    for p in puzzles:
        pid = str(p.get("puzzle_id") or str(p.get("id", "")).removeprefix("lichess_"))
        gt = str(p.get("ground_truth_best_uci", "")).strip()
        if not gt:
            continue
        info = pred_map.get(pid) or {}
        mv = str(info.get("move", "")).strip()
        board = chess.Board(p["fen"])
        is_legal = False
        try:
            is_legal = chess.Move.from_uci(mv) in board.legal_moves
        except ValueError:
            is_legal = False
        is_fallback = bool(info.get("fallback_used", False)) or not is_legal
        if is_fallback or mv != gt:
            failed.append(
                {
                    "puzzle": p,
                    "puzzle_id": pid,
                    "failed_move": mv,
                    "reason": "illegal_fallback" if is_fallback else "wrong_move",
                }
            )
    return failed


def build_reeval_prompt(
    failed_items: list[dict[str, Any]],
    router: Router,
) -> str:
    """Build a blind Pass-2 re-evaluation prompt (NO ground truth) excluding failed candidates."""
    unique_skills: set[str] = set()
    blocks: list[str] = []
    for item in failed_items:
        p = item["puzzle"]
        router.reset()
        plan = router.plan(p["fen"], ply=int(p["ply"]))
        unique_skills.update(plan.active_branches)
        blocks.append(
            f"## {item['puzzle_id']} (active_skills={plan.active_branches})\n"
            f"avoid_previous_move: {item['failed_move']} (reason: {item['reason']} — reconsider deeply!)\n"
            f"FEN: {p['fen']}\n"
            f"{format_board_summary(p['fen'], include_forcing=True)}\n"
            f"legal_moves: {' '.join(plan.features.legal_moves_uci)}\n"
        )

    skill_section = "\n\n".join(router.skill_texts[s] for s in sorted(unique_skills))
    return "\n".join(
        [
            "Do NOT call any tools or read any files. Solve solely from this prompt.",
            "Pass-2 Re-Evaluation: Re-examine each uncertain position below (flagged for low confidence, gap, or fallback).",
            "Re-examine ALL forcing checks, captures, quiet moves, and defensive replies carefully. "
            "Reconsider avoid_previous_move if a stronger continuation exists.",
            'Return ONLY a strict JSON object mapping puzzle_id -> {"move": "<uci>", "confidence": <0.0-1.0>}.',
            "",
            "# UNIQUE ACTIVE SKILLS",
            skill_section,
            "",
            "# FAILED PUZZLES TO RE-EVALUATE",
            "\n".join(blocks),
        ]
    )


def summarize_reeval(
    puzzles: list[dict[str, Any]],
    pass1_preds: dict[str, dict[str, Any]],
    pass2_preds: dict[str, dict[str, Any]],
    pass1_tokens_in: int,
    pass2_tokens_in: int,
    tier: str,
    est_tokens_out_per_call: int = 45,
) -> dict[str, Any]:
    """Compute Pass-1 vs Pass-2 recovery accuracy, fallback counts, tokens, and cost."""
    n = len(puzzles)
    p1_ok = 0
    p1_fb = 0
    p2_fb = 0
    recovered = 0
    final_ok = 0

    for p in puzzles:
        pid = str(p["puzzle_id"])
        gt = str(p["ground_truth_best_uci"])
        board = chess.Board(p["fen"])

        m1 = str((pass1_preds.get(pid) or {}).get("move", "")).strip()
        try:
            l1 = chess.Move.from_uci(m1) in board.legal_moves
        except ValueError:
            l1 = False
        if not l1 or bool((pass1_preds.get(pid) or {}).get("fallback_used", False)):
            p1_fb += 1

        if l1 and m1 == gt:
            p1_ok += 1
            final_ok += 1
            continue

        if pid in pass2_preds:
            m2 = str((pass2_preds.get(pid) or {}).get("move", "")).strip()
            try:
                l2 = chess.Move.from_uci(m2) in board.legal_moves
            except ValueError:
                l2 = False
            if not l2 or bool((pass2_preds.get(pid) or {}).get("fallback_used", False)):
                p2_fb += 1
            if l2 and m2 == gt:
                recovered += 1
                final_ok += 1

    total_in = pass1_tokens_in + pass2_tokens_in
    total_out = (n + len(pass2_preds)) * est_tokens_out_per_call
    avg_in = total_in / max(1, n)
    avg_out = total_out / max(1, n)
    cost_1k = estimate_cost_per_1k(tier, avg_in, avg_out)

    return {
        "tier": tier,
        "puzzles_total": n,
        "pass1_correct": p1_ok,
        "pass1_accuracy": round(p1_ok / max(1, n), 4),
        "pass1_fallback_count": p1_fb,
        "pass1_fallback_rate": round(p1_fb / max(1, n), 4),
        "reeval_attempted": len(pass2_preds),
        "reeval_recovered": recovered,
        "pass2_fallback_count": p2_fb,
        "final_correct": final_ok,
        "final_accuracy": round(final_ok / max(1, n), 4),
        "pass1_tokens_in": pass1_tokens_in,
        "pass2_tokens_in": pass2_tokens_in,
        "total_tokens_in_with_reeval": total_in,
        "tokens_per_final_solve": round(total_in / final_ok, 1) if final_ok > 0 else None,
        "est_cost_per_1k_with_reeval": cost_1k,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-evaluate wrong/fallback puzzles from a trace.")
    parser.add_argument("--trace", required=True, help="Path to Pass-1 JSONL trace.")
    parser.add_argument("--puzzles", default="data/lichess_hard_puzzles.json")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--tier", default="flash")
    args = parser.parse_args(argv)

    puzzles = json.loads(Path(args.puzzles).read_text(encoding="utf-8"))
    trace = load_trace(args.trace)
    failed = find_uncertain_puzzles(puzzles, trace)

    pass1_preds = {
        str(r.get("position_id", "")).removeprefix("lichess_"): {
            "move": str(r.get("selected_move", "")),
            "fallback_used": bool(r.get("fallback_used", False)),
        }
        for r in trace
    }
    pass1_tokens_in = sum(int(r.get("tokens_in_total", 0)) for r in trace)

    router = Router("skills", "data/opening_book.json")
    config = LLMConfig.from_env(mock_override=True if args.mock else None)
    runner = DAGRunner(router=router, client=build_llm_client(config), config=config)

    pass2_preds: dict[str, dict[str, Any]] = {}
    pass2_tokens_in = 0
    for item in failed:
        p = item["puzzle"]
        router.reset()
        rec, _ = runner.run_dag_step(
            fen=p["fen"],
            ply=int(p["ply"]),
            move_history=None,
            handoff_in=None,
            position_id=p["id"],
        )
        pass2_preds[item["puzzle_id"]] = {
            "move": rec["selected_move"],
            "fallback_used": rec["fallback_used"],
        }
        pass2_tokens_in += int(rec["tokens_in_total"])

    summary = summarize_reeval(
        puzzles=puzzles,
        pass1_preds=pass1_preds,
        pass2_preds=pass2_preds,
        pass1_tokens_in=pass1_tokens_in,
        pass2_tokens_in=pass2_tokens_in,
        tier=args.tier,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

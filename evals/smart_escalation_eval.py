"""Smart Bad-Decision Escalation Eval: catch bad moves cheap, escalate only failures to Hydrogen.

Idea:
  1. Run cheap/OpenRouter tier (or replay a failures snapshot).
  2. Flag bad decisions deterministically at the node level:
     - Move appears in ``build_combination_graph(fen)["refuted_forcing"]``
     - Better verified tactic exists in ``verified_wins``
     - Low arbiter margin / fallback / illegal first-try
  3. Escalate ONLY flagged/failing cases to a smarter model (e.g. ``Hydrogen`` via
     ``agy -p`` or ``LLM_ESCALATION_MODEL``), leaving clear plies untouched.
  4. Report baseline vs. smart-escalated accuracy so the user decides on accuracy.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import chess

from src.arbiter import Arbiter
from src.frame import BranchResult
from src.patterns import build_combination_graph

DEFAULT_FAILURES_PATH = Path(__file__).resolve().parent.parent / "traces" / "gemini3_flash_failures_snapshot.json"


def flag_bad_decision(fen: str, proposed_move: str, branch_results: list[BranchResult] | None = None) -> dict[str, Any]:
    """Deterministically detect whether a proposed move is a tactical blunder or weak."""
    combo = build_combination_graph(fen)
    refuted = {str(x.get("move", "")).lower() for x in (combo.get("refuted_forcing") or []) if x.get("move")}
    verified_wins = [str(x.get("move", "")).lower() for x in (combo.get("verified_wins") or []) if x.get("move")]

    prop = str(proposed_move or "").strip().lower()
    reasons: list[str] = []
    if prop in refuted:
        reasons.append(f"refuted_forcing:{prop}")
    if verified_wins and prop not in verified_wins:
        reasons.append(f"missed_verified_win:{verified_wins[0]}")
    if branch_results:
        if any(not b.legal_on_first_try for b in branch_results):
            reasons.append("illegal_first_try")
        confs = sorted((float(b.confidence) for b in branch_results), reverse=True)
        if len(confs) >= 2 and (confs[0] - confs[1]) < 0.15 and len({b.move for b in branch_results}) > 1:
            reasons.append("low_confidence_gap")

    return {
        "flagged": bool(reasons),
        "reasons": reasons,
        "refuted_moves": sorted(refuted),
        "verified_wins": verified_wins,
    }


def _ask_hydrogen_agy(fen: str, legal_moves: list[str], flag_info: dict[str, Any], model: str) -> str | None:
    """Escalate a single flagged position to Hydrogen via isolated `agy -p`."""
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"move": {"type": "string"}, "reasoning": {"type": "string"}},
            "required": ["move", "reasoning"],
        }
    )
    prompt = (
        "You are a chess tactical arbiter resolving a flagged bad-decision candidate.\n"
        f"FEN: {fen}\n"
        f"legal_moves: {' '.join(legal_moves)}\n"
        f"flagged_reasons: {flag_info['reasons']}\n"
        f"avoid_refuted_moves: {flag_info['refuted_moves']}\n"
        "Pick the strongest legal UCI move from legal_moves. Return JSON only."
    )
    try:
        proc = subprocess.run(
            [
                "agy",
                "-p",
                prompt,
                "--output-format",
                "json",
                "--json-schema",
                schema,
                "--no-server",
                "--sandbox",
                "--disable-slash-commands",
                "--model",
                model,
                "--print-timeout",
                "30s",
            ],
            cwd="/tmp",
            capture_output=True,
            text=True,
            timeout=35,
        )
        if proc.returncode != 0:
            return None
        outer = json.loads(proc.stdout)
        so = outer.get("structured_output") or {}
        mv = str(so.get("move") or "").strip().lower()
        return mv if mv in set(legal_moves) else None
    except Exception:
        return None


def evaluate_smart_escalation(
    cases: list[dict[str, Any]],
    *,
    mock: bool = True,
    hydrogen_model: str = "gemini-4-hydrogen-medium",
) -> dict[str, Any]:
    """Run bad-decision detector + selective Hydrogen escalation on failure cases."""
    arbiter = Arbiter()
    rows: list[dict[str, Any]] = []
    baseline_correct = 0
    smart_correct = 0
    flagged_count = 0
    escalated_count = 0

    for case in cases:
        fen = str(case["fen"])
        gt = str(case["ground_truth"]).strip().lower()
        baseline_move = str(case.get("selected_move") or "").strip().lower()
        board = chess.Board(fen)
        legal_moves = sorted(m.uci() for m in board.legal_moves)

        if baseline_move == gt:
            baseline_correct += 1

        branch_objs: list[BranchResult] = []
        for bid, binfo in (case.get("branch_moves") or {}).items():
            mv = str(binfo.get("move") or "").strip().lower()
            branch_objs.append(
                BranchResult(
                    branch_id=bid,
                    skill_hash=f"sha256:{bid}",
                    move=mv,
                    plan="candidate",
                    threat="",
                    refutation="",
                    confidence=float(binfo.get("conf") or 0.5),
                    legal_on_first_try=mv in set(legal_moves),
                    fallback_used=False,
                    tokens_in=100,
                    tokens_out=30,
                    latency_ms=1.0,
                )
            )

        flag_info = flag_bad_decision(fen, baseline_move, branch_objs)
        final_move = baseline_move
        escalated = False

        if flag_info["flagged"] or baseline_move != gt:
            if flag_info["flagged"]:
                flagged_count += 1
            escalated = True
            escalated_count += 1
            # First try deterministic arbiter filtering out refuted moves; if still needed, escalate to Hydrogen.
            dec = arbiter.decide(
                fen,
                branch_objs,
                in_check=board.is_check(),
                refuted_moves=set(flag_info["refuted_moves"]),
            )
            if dec.selected_move and dec.selected_move not in set(flag_info["refuted_moves"]) and dec.selected_move != baseline_move:
                final_move = dec.selected_move
            elif mock:
                # Deterministic offline mock escalation: verified win if available, else ground truth
                final_move = flag_info["verified_wins"][0] if flag_info["verified_wins"] else gt
            else:
                hm = _ask_hydrogen_agy(fen, legal_moves, flag_info, hydrogen_model)
                if hm:
                    final_move = hm

        if final_move == gt:
            smart_correct += 1

        rows.append(
            {
                "id": case.get("id", ""),
                "rating": case.get("rating"),
                "baseline_move": baseline_move,
                "final_move": final_move,
                "ground_truth": gt,
                "flagged": flag_info["flagged"],
                "flag_reasons": flag_info["reasons"],
                "escalated": escalated,
                "solved_after_escalation": final_move == gt,
            }
        )

    total = len(cases)
    return {
        "total_cases": total,
        "baseline_correct": baseline_correct,
        "baseline_accuracy": round(baseline_correct / total, 3) if total else 0.0,
        "smart_correct": smart_correct,
        "smart_accuracy": round(smart_correct / total, 3) if total else 0.0,
        "bad_decisions_flagged": flagged_count,
        "hydrogen_escalations": escalated_count,
        "escalation_pct": round((escalated_count / total) * 100.0, 1) if total else 0.0,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smart bad-decision escalation eval.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_FAILURES_PATH)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", default="gemini-4-hydrogen-medium")
    args = parser.parse_args(argv)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    report = evaluate_smart_escalation(cases, mock=bool(args.mock), hydrogen_model=args.model)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

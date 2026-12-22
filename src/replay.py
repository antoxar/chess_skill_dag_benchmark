"""Node-isolated replay CLI for testing a single swapped SKILL.md against a frozen trace ply."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.frame import TypedHandoff
from src.router import compute_skill_hash
from src.runner import LLMConfig, build_llm_client, run_single_branch
from src.trace import load_trace


def _select_baseline_branch(
    record: dict[str, Any],
    replayed_skill_id: str,
    explicit_branch_id: str | None = None,
) -> dict[str, Any] | None:
    branches = record.get("branch_results") or []
    if not branches:
        return None
    if explicit_branch_id:
        for b in branches:
            if b.get("branch_id") == explicit_branch_id:
                return b
    for b in branches:
        if b.get("branch_id") == replayed_skill_id:
            return b
    winner = record.get("winner_branch")
    for b in branches:
        if b.get("branch_id") == winner:
            return b
    return branches[0]


def replay_node(
    trace_path: str | Path,
    ply: int,
    skill_path: str | Path,
    branch_id: str | None = None,
    mock: bool | None = None,
    position_id: str | None = None,
) -> dict[str, Any]:
    """Replay a single frozen ply (or position_id) with one replaced SKILL.md and return a JSON delta."""
    trace_file = Path(trace_path)
    skill_file = Path(skill_path)

    records = load_trace(trace_file)
    if position_id is not None:
        record = next((r for r in records if str(r.get("position_id", "")) == str(position_id)), None)
    else:
        record = next((r for r in records if int(r.get("ply", -1)) == int(ply)), None)
    if record is None:
        available = [(r.get("position_id"), r.get("ply")) for r in records]
        raise ValueError(f"Target position_id={position_id!r} ply={ply} not found in {trace_file}. Available: {available}")

    skill_text = skill_file.read_text(encoding="utf-8")
    replayed_skill_id = skill_file.name.removesuffix(".SKILL.md").removesuffix(".md")
    skill_hash_after = compute_skill_hash(skill_text)

    fen = str(record["fen"])
    legal_moves = list(record["legal_moves"])
    handoff_in = TypedHandoff.from_dict(record.get("handoff_in"))
    evicted_ids = [
        sid for sid in (record.get("evicted_on_transition") or []) if sid != replayed_skill_id
    ]
    baseline = _select_baseline_branch(record, replayed_skill_id, explicit_branch_id=branch_id)
    board_ctx = (record.get("board_contexts") or {}).get(
        baseline.get("branch_id") if baseline else replayed_skill_id
    )

    config = LLMConfig.from_env(mock_override=mock)
    client = build_llm_client(config)

    result = run_single_branch(
        client=client,
        config=config,
        branch_id=replayed_skill_id,
        skill_text=skill_text,
        skill_hash=skill_hash_after,
        fen=fen,
        legal_moves=legal_moves,
        handoff_in=handoff_in,
        evicted_skills=evicted_ids,
        evicted_hashes={},
        board_context=board_ctx,
    )

    skill_hash_before = baseline.get("skill_hash") if baseline else None
    move_before = baseline.get("move") if baseline else record.get("selected_move")
    conf_before = float(baseline.get("confidence", 0.0)) if baseline else None
    legal_before = (
        bool(baseline.get("legal_on_first_try"))
        if baseline
        else record.get("legal_on_first_try")
    )
    tokens_in_before = int(baseline.get("tokens_in", 0)) if baseline else 0

    return {
        "trace": str(trace_file),
        "ply": int(ply),
        "position_id": record.get("position_id", ""),
        "fen": fen,
        "replayed_skill": replayed_skill_id,
        "baseline_branch": baseline.get("branch_id") if baseline else None,
        "skill_hash_before": skill_hash_before,
        "skill_hash_after": skill_hash_after,
        "move_before": move_before,
        "move_after": result.move,
        "move_changed": move_before != result.move,
        "confidence_before": conf_before,
        "confidence_after": result.confidence,
        "confidence_delta": round(result.confidence - conf_before, 3) if conf_before is not None else None,
        "legal_on_first_try_before": legal_before,
        "legal_on_first_try_after": result.legal_on_first_try,
        "tokens_in_before": tokens_in_before,
        "tokens_in_after": result.tokens_in,
        "tokens_in_delta": result.tokens_in - tokens_in_before,
        "latency_ms_after": result.latency_ms,
        "plan_after": result.plan,
        "threat_after": result.threat,
        "refutation_after": result.refutation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay a single frozen trace ply with one swapped SKILL.md."
    )
    parser.add_argument("--trace", required=True, help="Path to JSONL trace file.")
    parser.add_argument("--ply", type=int, required=True, help="Ply number to replay.")
    parser.add_argument("--skill", required=True, help="Path to replacement SKILL.md file.")
    parser.add_argument(
        "--branch",
        default=None,
        help="Optional baseline branch_id from the trace to diff against.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force deterministic offline mock LLM mode.",
    )
    args = parser.parse_args(argv)

    delta = replay_node(
        trace_path=args.trace,
        ply=args.ply,
        skill_path=args.skill,
        branch_id=args.branch,
        mock=True if args.mock else None,
    )
    print(json.dumps(delta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

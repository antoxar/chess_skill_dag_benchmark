"""Deterministic arbiter decision tree over isolated branch outputs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import chess

from src.frame import BranchResult

EscalationFn = Callable[[str, list[dict[str, Any]]], dict[str, Any]]


@dataclass
class ArbiterDecision:
    """Outcome of the arbiter decision tree for a single ply."""

    selected_move: str
    winner_branch: str
    reason: str  # consensus | priority_rule | confidence_gap | escalation | fallback
    escalation_triggered: bool
    fallback_used: bool
    evicted_losing_branches: list[str]
    valid_candidates: list[str]
    escalation_tokens_in: int = 0
    escalation_tokens_out: int = 0
    escalation_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compact_handoffs(valid_branches: list[BranchResult]) -> list[dict[str, Any]]:
    """Build compact branch summaries for escalation with no full SKILL.md bodies or hashes."""
    return [
        {
            "branch_id": b.branch_id,
            "move": b.move,
            "plan": " ".join(b.plan.split())[:120],
            "threat": " ".join(b.threat.split())[:100],
            "refutation": " ".join(b.refutation.split())[:100],
            "confidence": round(float(b.confidence), 3),
        }
        for b in valid_branches
    ]


class Arbiter:
    """Resolves competing branch proposals via a deterministic decision tree."""

    def __init__(
        self,
        tactics_priority_confidence: float = 0.8,
        confidence_gap_threshold: float = 0.25,
        *,
        require_forcing_for_priority: bool = False,
        require_confidence_lead_for_priority: bool = False,
        require_verified_for_priority: bool = False,
    ) -> None:
        self.tactics_priority_confidence = tactics_priority_confidence
        self.confidence_gap_threshold = confidence_gap_threshold
        self.require_forcing_for_priority = require_forcing_for_priority
        self.require_confidence_lead_for_priority = require_confidence_lead_for_priority
        self.require_verified_for_priority = require_verified_for_priority

    def decide(
        self,
        fen: str,
        branch_results: list[BranchResult],
        in_check: bool = False,
        escalation_fn: EscalationFn | None = None,
        refuted_moves: set[str] | None = None,
        verified_moves: set[str] | None = None,
    ) -> ArbiterDecision:
        board = chess.Board(fen)
        legal_moves = sorted(move.uci() for move in board.legal_moves)
        legal_set = set(legal_moves)

        if not legal_moves:
            return ArbiterDecision(
                selected_move="",
                winner_branch="fallback",
                reason="fallback",
                escalation_triggered=False,
                fallback_used=True,
                evicted_losing_branches=[b.branch_id for b in branch_results],
                valid_candidates=[],
            )

        valid = [b for b in branch_results if b.move in legal_set]
        # Never let an illegal-move fallback (fallback_used=True) beat a real legal proposal.
        non_fallback_valid = [b for b in valid if not b.fallback_used]
        if non_fallback_valid:
            valid = non_fallback_valid

        if refuted_moves:
            non_refuted = [b for b in valid if b.move not in refuted_moves]
            if non_refuted:
                valid = non_refuted
        valid_candidates = [b.move for b in valid]

        # 1. No legal proposals -> deterministic safe fallback.
        if not valid:
            fallback_move = legal_moves[0]
            return ArbiterDecision(
                selected_move=fallback_move,
                winner_branch="fallback",
                reason="fallback",
                escalation_triggered=False,
                fallback_used=True,
                evicted_losing_branches=[b.branch_id for b in branch_results],
                valid_candidates=[],
            )

        # 2. Consensus: all valid branches picked the same move.
        unique_moves = {b.move for b in valid}
        if len(unique_moves) == 1:
            winner = sorted(valid, key=lambda b: (-b.confidence, b.branch_id))[0]
            return ArbiterDecision(
                selected_move=winner.move,
                winner_branch=winner.branch_id,
                reason="consensus",
                escalation_triggered=False,
                fallback_used=winner.fallback_used,
                evicted_losing_branches=[
                    b.branch_id for b in branch_results if b.branch_id != winner.branch_id
                ],
                valid_candidates=valid_candidates,
            )

        # 3. Priority rule: in check or high-confidence forcing tactics branch.
        tactics = next((b for b in valid if b.branch_id == "tactics_forcing"), None)
        if tactics is not None:
            tactics_is_forcing = in_check
            if not tactics_is_forcing and self.require_forcing_for_priority:
                try:
                    mv = chess.Move.from_uci(tactics.move)
                    tactics_is_forcing = mv in board.legal_moves and (
                        board.gives_check(mv) or board.is_capture(mv) or mv.promotion is not None
                    )
                except Exception:
                    tactics_is_forcing = False
            else:
                tactics_is_forcing = True
            other_max_conf = max(
                (b.confidence for b in valid if b.branch_id != "tactics_forcing"),
                default=0.0,
            )
            conf_ok = tactics.confidence >= self.tactics_priority_confidence and (
                not self.require_confidence_lead_for_priority
                or tactics.confidence >= other_max_conf
            )
            verified_ok = (
                not self.require_verified_for_priority
                or escalation_fn is None
                or not verified_moves
                or tactics.move in verified_moves
            )
            if verified_ok and (in_check or (tactics_is_forcing and conf_ok)):
                return ArbiterDecision(
                    selected_move=tactics.move,
                    winner_branch=tactics.branch_id,
                    reason="priority_rule",
                    escalation_triggered=False,
                    fallback_used=tactics.fallback_used,
                    evicted_losing_branches=[
                        b.branch_id for b in branch_results if b.branch_id != tactics.branch_id
                    ],
                    valid_candidates=valid_candidates,
                )

        # 4. Confidence gap: top1 leads top2 by >= threshold.
        sorted_valid = sorted(valid, key=lambda b: (-b.confidence, b.branch_id))
        if sorted_valid[0].confidence - sorted_valid[1].confidence >= self.confidence_gap_threshold:
            winner = sorted_valid[0]
            return ArbiterDecision(
                selected_move=winner.move,
                winner_branch=winner.branch_id,
                reason="confidence_gap",
                escalation_triggered=False,
                fallback_used=winner.fallback_used,
                evicted_losing_branches=[
                    b.branch_id for b in branch_results if b.branch_id != winner.branch_id
                ],
                valid_candidates=valid_candidates,
            )

        # 5. Conflict -> escalation with compact branch handoffs only.
        compact = _compact_handoffs(sorted_valid)
        esc_tokens_in = 0
        esc_tokens_out = 0
        esc_latency_ms = 0.0
        esc_fallback = False

        chosen_move = sorted_valid[0].move
        winner_branch = "escalation"

        if escalation_fn is not None:
            esc_result = escalation_fn(fen, compact)
            esc_tokens_in = int(esc_result.get("tokens_in", 0))
            esc_tokens_out = int(esc_result.get("tokens_out", 0))
            esc_latency_ms = float(esc_result.get("latency_ms", 0.0))
            candidate = str(esc_result.get("move", "")).strip().lower()
            if candidate in legal_set and (not refuted_moves or candidate not in refuted_moves):
                chosen_move = candidate
                matching = [b for b in sorted_valid if b.move == chosen_move]
                if matching:
                    winner_branch = matching[0].branch_id
            else:
                esc_fallback = True
                winner_branch = sorted_valid[0].branch_id
        else:
            esc_fallback = True
            winner_branch = sorted_valid[0].branch_id

        return ArbiterDecision(
            selected_move=chosen_move,
            winner_branch=winner_branch,
            reason="escalation",
            escalation_triggered=True,
            fallback_used=esc_fallback,
            evicted_losing_branches=[
                b.branch_id for b in branch_results if b.branch_id != winner_branch
            ],
            valid_candidates=valid_candidates,
            escalation_tokens_in=esc_tokens_in,
            escalation_tokens_out=esc_tokens_out,
            escalation_latency_ms=esc_latency_ms,
        )

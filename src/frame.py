"""Isolated frame builder, typed handoffs, and evicted-skill leak assertions."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

SUMMARY_MAX_CHARS = 240
_MIN_DISTINCTIVE_LINE_LEN = 28

FIXED_PREFIX = (
    "You are a focused chess analysis branch. "
    "Evaluate the given position strictly through the single active skill checklist provided below. "
    "Solve the position internally and choose exactly one legal UCI move from legal_moves. "
    "Respond ONLY with a single compact JSON object containing keys: "
    "move (string, UCI), plan (string, <=12 words), threat (string, <=12 words), "
    "refutation (string, <=12 words), confidence (float in [0.0, 1.0]). "
    "Do not list alternative candidates or include markdown prose outside JSON."
)


class EvictedSkillLeakError(AssertionError):
    """Raised when an evicted skill ID, hash, or checklist body leaks into a frame."""


def _compact_text(text: str, max_chars: int = SUMMARY_MAX_CHARS) -> str:
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


@dataclass
class TypedHandoff:
    """Compact state carried across plies without retaining evicted skill prompts."""

    ply: int
    phase: str
    last_move: str
    summary: str

    def __post_init__(self) -> None:
        self.summary = _compact_text(self.summary, SUMMARY_MAX_CHARS)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> TypedHandoff | None:
        if not data:
            return None
        return cls(
            ply=int(data.get("ply", 0)),
            phase=str(data.get("phase", "")),
            last_move=str(data.get("last_move", "")),
            summary=str(data.get("summary", "")),
        )


@dataclass
class BranchResult:
    """Normalized output of a single isolated skill branch."""

    branch_id: str
    skill_hash: str
    move: str
    plan: str
    threat: str
    refutation: str
    confidence: float
    legal_on_first_try: bool
    fallback_used: bool
    tokens_in: int
    tokens_out: int
    latency_ms: float
    execution_path: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BranchResult:
        return cls(
            branch_id=str(data["branch_id"]),
            skill_hash=str(data.get("skill_hash", "")),
            move=str(data.get("move", "")),
            plan=str(data.get("plan", "")),
            threat=str(data.get("threat", "")),
            refutation=str(data.get("refutation", "")),
            confidence=float(data.get("confidence", 0.0)),
            legal_on_first_try=bool(data.get("legal_on_first_try", False)),
            fallback_used=bool(data.get("fallback_used", False)),
            tokens_in=int(data.get("tokens_in", 0)),
            tokens_out=int(data.get("tokens_out", 0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            execution_path=[str(x) for x in (data.get("execution_path") or [])],
        )


def build_isolated_frame(
    fixed_prefix: str,
    skill_text: str,
    fen: str,
    legal_moves: list[str],
    handoff_in: TypedHandoff | None,
    board_context: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages containing only the fixed prefix, one skill, FEN, legal moves, and typed handoff."""
    handoff_block = "none"
    if handoff_in is not None:
        perspective = "opponent_prev_turn" if " w " in fen and handoff_in.ply % 2 == 1 or " b " in fen and handoff_in.ply % 2 == 0 else "prev_turn"
        handoff_block = (
            f"perspective={perspective} | ply={handoff_in.ply} | phase={handoff_in.phase} | "
            f"last_move={handoff_in.last_move or 'none'} | "
            f"summary={handoff_in.summary}"
        )

    context_block = f"{board_context.strip()}\n" if board_context else ""
    system_content = f"{fixed_prefix.strip()}\n\n# ACTIVE SKILL\n{skill_text.strip()}"
    user_content = (
        f"FEN: {fen}\n"
        f"{context_block}"
        f"legal_moves: {' '.join(legal_moves)}\n"
        f"handoff_in: {handoff_block}\n"
        "Return strict JSON now."
    )

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def _distinctive_lines(skill_text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in skill_text.splitlines():
        line = raw_line.strip()
        if not line or line == "---":
            continue
        if len(line) >= _MIN_DISTINCTIVE_LINE_LEN:
            lines.append(line)
    return lines


def assert_no_evicted_leak(
    messages: list[dict[str, str]],
    evicted_skills: Mapping[str, str] | Iterable[str],
    evicted_hashes: Mapping[str, str] | Iterable[str] | None = None,
) -> None:
    """Assert that no evicted skill ID, hash, or checklist body appears in messages."""
    payload = "\n".join(str(msg.get("content", "")) for msg in messages)

    # Check evicted hashes (both full "sha256:<hex>" and raw "<hex>").
    hash_items: list[str] = []
    if isinstance(evicted_hashes, Mapping):
        hash_items.extend(str(h) for h in evicted_hashes.values() if h)
    elif evicted_hashes is not None:
        hash_items.extend(str(h) for h in evicted_hashes if h)

    for full_hash in hash_items:
        if full_hash in payload:
            raise EvictedSkillLeakError(f"Evicted skill hash leaked into frame: {full_hash}")
        if full_hash.startswith("sha256:"):
            raw_hex = full_hash.removeprefix("sha256:")
            if raw_hex and raw_hex in payload:
                raise EvictedSkillLeakError(f"Evicted raw skill hash leaked into frame: {raw_hex}")

    # Check evicted skill IDs and (when provided as mapping) skill text / distinctive lines.
    if isinstance(evicted_skills, Mapping):
        for skill_id, skill_text in evicted_skills.items():
            sid = str(skill_id).strip()
            if sid and re.search(rf"\b{re.escape(sid)}\b", payload):
                raise EvictedSkillLeakError(f"Evicted skill ID leaked into frame: {sid}")
            if skill_text:
                stripped = skill_text.strip()
                if stripped and stripped in payload:
                    raise EvictedSkillLeakError(f"Evicted full skill body leaked into frame: {sid}")
                for line in _distinctive_lines(stripped):
                    if line in payload:
                        raise EvictedSkillLeakError(
                            f"Evicted skill line from '{sid}' leaked into frame: {line!r}"
                        )
    else:
        for skill_id in evicted_skills:
            sid = str(skill_id).strip()
            if sid and re.search(rf"\b{re.escape(sid)}\b", payload):
                raise EvictedSkillLeakError(f"Evicted skill ID leaked into frame: {sid}")


def sanitize_handoff_summary(
    summary: str,
    evicted_skill_ids: Iterable[str],
    evicted_hashes: Iterable[str],
) -> str:
    """Remove accidental evicted skill IDs or hashes from a handoff summary and enforce max length."""
    cleaned = summary
    for full_hash in evicted_hashes:
        if not full_hash:
            continue
        cleaned = cleaned.replace(full_hash, "[evicted]")
        if full_hash.startswith("sha256:"):
            raw_hex = full_hash.removeprefix("sha256:")
            if raw_hex:
                cleaned = cleaned.replace(raw_hex, "[evicted]")
    for skill_id in evicted_skill_ids:
        sid = str(skill_id).strip()
        if sid:
            cleaned = re.sub(rf"\b{re.escape(sid)}\b", "[evicted]", cleaned)
    return _compact_text(cleaned, SUMMARY_MAX_CHARS)

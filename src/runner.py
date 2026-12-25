"""Runner orchestrating opening book fast-path, parallel DAG fan-out, and flat baseline."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import chess
from dotenv import load_dotenv

from src.arbiter import Arbiter
from src.features import classify_game_phase, classify_game_type, extract_features, format_board_summary
from src.frame import (
    FIXED_PREFIX,
    BranchResult,
    TypedHandoff,
    assert_no_evicted_leak,
    build_isolated_frame,
    sanitize_handoff_summary,
)
from src.patterns import build_combination_graph, format_stage_context
from src.router import Router
from src.trace import TraceWriter

_PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}
_CENTER_SQUARES = frozenset({chess.D4, chess.E4, chess.D5, chess.E5})
_EXTENDED_CENTER = frozenset(
    {chess.C3, chess.D3, chess.E3, chess.F3, chess.C4, chess.F4, chess.C5, chess.F5, chess.C6, chess.D6, chess.E6, chess.F6}
)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_MOVE_FIELD_RE = re.compile(r'"move"\s*:\s*"([a-h][1-8][a-h][1-8][qrbn]?)"', re.IGNORECASE)
_CONF_FIELD_RE = re.compile(r'"confidence"\s*:\s*([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    # Recover valid move/confidence even when reasoning models truncate before closing `}`.
    mv_match = _MOVE_FIELD_RE.search(cleaned)
    if mv_match:
        cf_match = _CONF_FIELD_RE.search(cleaned)
        return {
            "move": mv_match.group(1).lower(),
            "plan": cleaned[:160],
            "threat": "",
            "refutation": "",
            "confidence": float(cf_match.group(1)) if cf_match else 0.0,
        }
    return {"move": "", "plan": cleaned[:160], "threat": "", "refutation": "", "confidence": 0.0}


def _extract_fen_from_messages(messages: list[dict[str, str]]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            for line in msg.get("content", "").splitlines():
                if line.startswith("FEN: "):
                    return line.removeprefix("FEN: ").strip()
    raise ValueError("Unable to find FEN in frame messages")


@dataclass
class LLMConfig:
    """Configuration for mock or OpenAI-compatible LLM backends."""

    mock: bool = True
    base_url: str | None = None
    api_key: str = ""
    model: str = "gpt-4o-mini"
    escalation_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    reasoning_enabled: bool | None = None
    escalation_reasoning_enabled: bool | None = None
    max_tokens: int | None = None
    timeout_s: float = 45.0

    @classmethod
    def from_env(cls, mock_override: bool | None = None) -> LLMConfig:
        load_dotenv()
        if mock_override is not None:
            mock = mock_override
        else:
            mock = os.getenv("LLM_MOCK", "0").strip().lower() in ("1", "true", "yes")

        base_url = os.getenv("LLM_BASE_URL", "").strip() or None
        is_local = bool(base_url and ("localhost" in base_url or "127.0.0.1" in base_url))
        is_openrouter = bool(base_url and "openrouter.ai" in base_url)
        if is_openrouter:
            api_key = (
                os.getenv("LLM_API_KEY", "").strip()
                or os.getenv("OPENROUTER_API_KEY", "").strip()
                or os.getenv("OPEN_ROUTER_TOKEN", "").strip()
                or os.getenv("OPENAI_API_KEY", "").strip()
            )
        else:
            api_key = (
                os.getenv("LLM_API_KEY", "").strip()
                or os.getenv("OPENAI_API_KEY", "").strip()
                or os.getenv("OPENROUTER_API_KEY", "").strip()
                or os.getenv("OPEN_ROUTER_TOKEN", "").strip()
                or ("ollama" if is_local else "")
            )
        model = os.getenv("LLM_MODEL", "").strip() or ("gemma3:4b" if is_local else "gpt-4o-mini")
        escalation_model = os.getenv("LLM_ESCALATION_MODEL", "").strip() or model

        reasoning_raw = os.getenv("LLM_REASONING_ENABLED", "").strip().lower()
        reasoning_enabled: bool | None = None
        if reasoning_raw in ("0", "false", "no", "off"):
            reasoning_enabled = False
        elif reasoning_raw in ("1", "true", "yes", "on"):
            reasoning_enabled = True

        max_tokens_raw = os.getenv("LLM_MAX_TOKENS", "").strip()
        max_tokens = int(max_tokens_raw) if max_tokens_raw else None

        timeout_raw = os.getenv("LLM_TIMEOUT_S", "").strip()
        timeout_s = float(timeout_raw) if timeout_raw else 45.0

        return cls(
            mock=mock,
            base_url=base_url,
            api_key=api_key,
            model=model,
            escalation_model=escalation_model,
            reasoning_enabled=reasoning_enabled,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )


class LLMClientProtocol(Protocol):
    call_count: int

    def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        meta: dict[str, Any] | None = None,
        reasoning_enabled: bool | None = None,
    ) -> dict[str, Any]: ...

    def escalate(
        self,
        fen: str,
        compact_handoffs: list[dict[str, Any]],
        model: str | None = None,
        ply: int = 20,
        stage_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


def _score_move_for_skill(board: chess.Board, move: chess.Move, branch_id: str, seed: int) -> float:
    """Lightweight deterministic chess heuristic tailored per skill branch."""
    score = 0.0
    moving_piece = board.piece_at(move.from_square)
    captured = board.piece_at(move.to_square)
    gives_check = board.gives_check(move)
    is_castle = board.is_castling(move)
    is_capture = captured is not None or board.is_en_passant(move)
    to_sq = move.to_square

    # Base tactical sense shared across branches.
    if is_capture:
        cap_val = _PIECE_VALUES[captured.piece_type] if captured else _PIECE_VALUES[chess.PAWN]
        att_val = _PIECE_VALUES[moving_piece.piece_type] if moving_piece else 100
        score += 120.0 + (cap_val - 0.35 * att_val) * 0.25
    if move.promotion:
        score += 450.0 + _PIECE_VALUES.get(move.promotion, 0) * 0.2
    if gives_check:
        score += 90.0
    if to_sq in _CENTER_SQUARES:
        score += 45.0
    elif to_sq in _EXTENDED_CENTER:
        score += 20.0

    # Skill-specific biases to produce realistic divergence / arbitration behavior.
    if branch_id == "tactics_forcing":
        if gives_check:
            score += 180.0
        if is_capture:
            score += 140.0
    elif branch_id in ("opening_principles", "open_game"):
        if is_castle:
            score += 150.0
        if moving_piece and moving_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            score += 65.0
        if moving_piece and moving_piece.piece_type == chess.QUEEN:
            score -= 60.0
    elif branch_id in ("semi_open_game", "closed_center"):
        if moving_piece and moving_piece.piece_type == chess.PAWN:
            score += 50.0
        if is_castle:
            score += 80.0
        if moving_piece and moving_piece.piece_type == chess.KNIGHT:
            score += 55.0
    elif branch_id == "anti_gambit_tactics":
        if is_capture:
            score += 90.0
        if is_castle:
            score += 120.0
        if moving_piece and moving_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            score += 70.0
    elif branch_id == "middlegame_attack":
        if gives_check:
            score += 70.0
        if moving_piece and moving_piece.piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP):
            score += 45.0
        if is_castle:
            score += 60.0
    elif branch_id == "single_queen_asymmetry":
        if moving_piece and moving_piece.piece_type in (chess.QUEEN, chess.ROOK, chess.KNIGHT):
            score += 60.0
    elif branch_id == "queenless_play":
        if moving_piece and moving_piece.piece_type == chess.KING:
            score += 95.0
        if moving_piece and moving_piece.piece_type == chess.ROOK:
            score += 75.0
    elif branch_id == "opposite_bishops":
        if moving_piece and moving_piece.piece_type == chess.BISHOP:
            score += 95.0
        if moving_piece and moving_piece.piece_type == chess.ROOK:
            score += 50.0
    elif branch_id == "endgame_conversion":
        if moving_piece and moving_piece.piece_type == chess.KING:
            score += 110.0
        if moving_piece and moving_piece.piece_type == chess.PAWN:
            score += 95.0
    elif branch_id == "flat":
        if is_castle:
            score += 70.0
        if moving_piece and moving_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            score += 40.0

    # Small deterministic perturbation derived from skill_hash/branch seed so replay swaps show delta.
    move_hash = hashlib.sha256(f"{seed}:{branch_id}:{move.uci()}".encode()).digest()[0]
    score += (move_hash / 255.0) * 18.0
    return score


class MockLLMClient:
    """Deterministic offline LLM client requiring no API keys or network."""

    def __init__(self) -> None:
        self.call_count = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        meta: dict[str, Any] | None = None,
        reasoning_enabled: bool | None = None,
    ) -> dict[str, Any]:
        del model
        start = time.perf_counter()
        self.call_count += 1
        meta = meta or {}
        branch_id = str(meta.get("branch_id", "flat"))
        skill_hash = str(meta.get("skill_hash", ""))
        fen = _extract_fen_from_messages(messages)
        board = chess.Board(fen)

        seed_material = f"{branch_id}:{skill_hash}:{fen}"
        seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:8], 16)

        legal_moves = sorted(board.legal_moves, key=lambda m: m.uci())
        ranked = sorted(
            legal_moves,
            key=lambda m: (-_score_move_for_skill(board, m, branch_id, seed), m.uci()),
        )
        chosen = ranked[0]
        top_score = _score_move_for_skill(board, ranked[0], branch_id, seed)
        second_score = _score_move_for_skill(board, ranked[1], branch_id, seed) if len(ranked) > 1 else 0.0
        margin = max(0.0, top_score - second_score)

        # Deterministic confidence tuned so real runs exercise consensus, priority_rule, confidence_gap, escalation.
        base_conf = 0.58 + min(0.32, margin / 400.0)
        if board.is_check() and branch_id == "tactics_forcing":
            base_conf = 0.92
        elif board.is_capture(chosen) and branch_id == "tactics_forcing":
            base_conf = max(base_conf, 0.84)
        hash_jitter = ((seed % 17) - 8) * 0.01
        confidence = round(max(0.45, min(0.96, base_conf + hash_jitter)), 3)

        san = board.san(chosen)
        payload = {
            "move": chosen.uci(),
            "plan": f"Favors {san} ({chosen.uci()}) to improve piece activity.",
            "threat": "Monitor central tactics and forcing checks on the next turn.",
            "refutation": f"If opponent grabs passively, follow up after {san} with development.",
            "confidence": confidence,
        }
        response_text = json.dumps(payload, ensure_ascii=False)
        prompt_text = "\n".join(m.get("content", "") for m in messages)

        # Small deterministic latency scaling with prompt length so DAG vs flat comparisons reflect reality.
        latency_ms = round((time.perf_counter() - start) * 1000.0 + len(prompt_text) / 6000.0 + 1.5, 3)

        return {
            "raw_text": response_text,
            "parsed": payload,
            "tokens_in": _estimate_tokens(prompt_text),
            "tokens_out": _estimate_tokens(response_text),
            "latency_ms": latency_ms,
        }

    def escalate(
        self,
        fen: str,
        compact_handoffs: list[dict[str, Any]],
        model: str | None = None,
        ply: int = 20,
        stage_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del model, ply, stage_cfg
        start = time.perf_counter()
        self.call_count += 1
        board = chess.Board(fen)
        legal_set = {m.uci() for m in board.legal_moves}

        prompt_text = json.dumps({"fen": fen, "candidates": compact_handoffs}, ensure_ascii=False)
        valid_candidates = [c for c in compact_handoffs if c.get("move") in legal_set]
        if valid_candidates:
            best = max(
                valid_candidates,
                key=lambda c: (
                    float(c.get("confidence", 0.0)),
                    1 if c.get("branch_id") == "tactics_forcing" else 0,
                    str(c.get("move", "")),
                ),
            )
            chosen_move = str(best["move"])
        else:
            chosen_move = sorted(legal_set)[0]

        response_obj = {
            "move": chosen_move,
            "reason": f"Escalation selected {chosen_move} from compact handoffs.",
        }
        response_text = json.dumps(response_obj, ensure_ascii=False)
        latency_ms = round((time.perf_counter() - start) * 1000.0 + 2.5, 3)
        return {
            "move": chosen_move,
            "tokens_in": _estimate_tokens(prompt_text),
            "tokens_out": _estimate_tokens(response_text),
            "latency_ms": latency_ms,
        }


class OpenAICompatibleClient:
    """OpenAI-compatible client supporting OpenAI, Ollama, vLLM, OpenRouter, and Google AI Studio."""

    def __init__(self, config: LLMConfig) -> None:
        from openai import OpenAI

        self.config = config
        kwargs: dict[str, Any] = {"api_key": config.api_key or "missing-key"}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        self._client = OpenAI(**kwargs)
        self.call_count = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        meta: dict[str, Any] | None = None,
        reasoning_enabled: bool | None = None,
    ) -> dict[str, Any]:
        from openai import RateLimitError

        del meta
        target_model = model or self.config.model
        backoffs = (2, 5, 10)
        start = time.perf_counter()
        self.call_count += 1
        response = None
        req_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "timeout": self.config.timeout_s,
        }
        r_flag = self.config.reasoning_enabled if reasoning_enabled is None else reasoning_enabled
        if self.config.max_tokens is not None:
            req_kwargs["max_tokens"] = self.config.max_tokens
        elif r_flag is True:
            req_kwargs["max_tokens"] = 4096
        if r_flag is not None:
            req_kwargs["extra_body"] = {"reasoning": {"enabled": r_flag}}

        for attempt in range(len(backoffs) + 1):
            try:
                response = self._client.chat.completions.create(**req_kwargs)
                break
            except RateLimitError:
                if attempt >= len(backoffs):
                    raise
                time.sleep(backoffs[attempt])
        assert response is not None
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        msg = response.choices[0].message
        raw_text = msg.content or getattr(msg, "reasoning", None) or "{}"
        parsed = _extract_json_object(raw_text)
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        usage = getattr(response, "usage", None)
        tokens_in = int(getattr(usage, "prompt_tokens", 0) or _estimate_tokens(prompt_text))
        tokens_out = int(getattr(usage, "completion_tokens", 0) or _estimate_tokens(raw_text))
        details = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
        return {
            "raw_text": raw_text,
            "parsed": parsed,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "reasoning_tokens": reasoning_tokens,
            "latency_ms": latency_ms,
        }

    def escalate(
        self,
        fen: str,
        compact_handoffs: list[dict[str, Any]],
        model: str | None = None,
        ply: int = 20,
        stage_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        board = chess.Board(fen)
        legal_moves = sorted(m.uci() for m in board.legal_moves)
        cfg = stage_cfg if stage_cfg is not None else {
            "include_forcing": True,
            "use_combo_graph": True,
            "use_historical_motifs": True,
            "use_middlegame_patterns": True,
            "use_endgame_patterns": True,
            "combo_max_branches": 5,
        }
        esc_ctx = format_stage_context(
            fen,
            classify_game_phase(extract_features(fen, ply=ply), ply=ply),
            "tactics_forcing",
            cfg,
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the chess escalation arbiter. Resolve the conflict using ONLY the FEN, "
                    "legal moves, and compact branch summaries. Return strict JSON: "
                    '{"move": "<uci>", "reason": "<short reason>"}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"FEN: {fen}\n"
                    f"{esc_ctx}\n"
                    f"legal_moves: {' '.join(legal_moves)}\n"
                    f"compact_handoffs: {json.dumps(compact_handoffs, ensure_ascii=False)}"
                ),
            },
        ]
        result = self.complete(
            messages,
            model=model or self.config.escalation_model,
            reasoning_enabled=self.config.escalation_reasoning_enabled,
        )
        parsed = result["parsed"]
        return {
            "move": str(parsed.get("move", "")).strip(),
            "tokens_in": result["tokens_in"],
            "tokens_out": result["tokens_out"],
            "latency_ms": result["latency_ms"],
        }


def build_llm_client(config: LLMConfig) -> LLMClientProtocol:
    if config.mock:
        return MockLLMClient()
    return OpenAICompatibleClient(config)


def run_single_branch(
    client: LLMClientProtocol,
    config: LLMConfig,
    branch_id: str,
    skill_text: str,
    skill_hash: str,
    fen: str,
    legal_moves: list[str],
    handoff_in: TypedHandoff | None,
    evicted_skills: dict[str, str] | None = None,
    evicted_hashes: dict[str, str] | None = None,
    board_context: str | None = None,
) -> BranchResult:
    """Execute one isolated skill branch with leak assertions and at most 1 illegal-move retry."""
    messages = build_isolated_frame(
        FIXED_PREFIX,
        skill_text,
        fen,
        legal_moves,
        handoff_in,
        board_context=board_context,
    )
    assert_no_evicted_leak(messages, evicted_skills or {}, evicted_hashes or {})

    if not legal_moves:
        return BranchResult(
            branch_id=branch_id,
            skill_hash=skill_hash,
            move="",
            plan="No legal moves.",
            threat="",
            refutation="",
            confidence=0.0,
            legal_on_first_try=False,
            fallback_used=True,
            tokens_in=0,
            tokens_out=0,
            latency_ms=0.0,
        )

    legal_set = set(legal_moves)
    meta = {"branch_id": branch_id, "skill_hash": skill_hash}

    first = client.complete(messages, model=config.model, meta=meta)
    parsed = first["parsed"]
    move = str(parsed.get("move", "")).strip().lower()
    tokens_in = int(first["tokens_in"])
    tokens_out = int(first["tokens_out"])
    latency_ms = float(first["latency_ms"])

    legal_on_first_try = move in legal_set
    fallback_used = False

    if not legal_on_first_try:
        retry_messages = list(messages) + [
            {"role": "assistant", "content": str(first["raw_text"])},
            {
                "role": "user",
                "content": (
                    f"Illegal move '{move}'. Pick EXACTLY ONE UCI move from: {' '.join(legal_moves)}. "
                    "Return strict JSON only."
                ),
            },
        ]
        assert_no_evicted_leak(retry_messages, evicted_skills or {}, evicted_hashes or {})
        second = client.complete(retry_messages, model=config.model, meta=meta)
        parsed = second["parsed"]
        move = str(parsed.get("move", "")).strip().lower()
        tokens_in += int(second["tokens_in"])
        tokens_out += int(second["tokens_out"])
        latency_ms += float(second["latency_ms"])

        if move not in legal_set:
            move = legal_moves[0]
            fallback_used = True

    if fallback_used:
        confidence = 0.0
    else:
        try:
            confidence = float(parsed.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

    raw_path = parsed.get("execution_path")
    execution_path = (
        [str(x).strip() for x in raw_path if str(x).strip()]
        if isinstance(raw_path, list)
        else []
    )

    return BranchResult(
        branch_id=branch_id,
        skill_hash=skill_hash,
        move=move,
        plan=str(parsed.get("plan", "")),
        threat=str(parsed.get("threat", "")),
        refutation=str(parsed.get("refutation", "")),
        confidence=round(confidence, 3),
        legal_on_first_try=legal_on_first_try,
        fallback_used=fallback_used,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=round(latency_ms, 3),
        execution_path=execution_path,
    )


class DAGRunner:
    """Runs positions in either feature-gated DAG mode or flat all-skills baseline mode."""

    def __init__(
        self,
        router: Router,
        arbiter: Arbiter | None = None,
        client: LLMClientProtocol | None = None,
        config: LLMConfig | None = None,
        stage_configs: dict[str, Any] | None = None,
    ) -> None:
        self.router = router
        self.arbiter = arbiter or Arbiter(
            tactics_priority_confidence=0.88,
            confidence_gap_threshold=0.20,
            require_forcing_for_priority=True,
            require_confidence_lead_for_priority=True,
            require_verified_for_priority=True,
        )
        self.config = config or LLMConfig.from_env()
        self.client = client or build_llm_client(self.config)
        self.stage_configs = stage_configs

    def run_dag_step(
        self,
        fen: str,
        ply: int,
        move_history: list[str] | None = None,
        handoff_in: TypedHandoff | None = None,
        position_id: str = "",
    ) -> tuple[dict[str, Any], TypedHandoff]:
        step_start = time.perf_counter()
        plan = self.router.plan(fen=fen, ply=ply, move_history=move_history)
        handoff_in_dict = handoff_in.to_dict() if handoff_in else None

        # Opening book fast-path: strictly 0 LLM calls and 0 tokens.
        if plan.book_move is not None:
            book_uci = str(plan.book_move["uci"])
            book_san = str(plan.book_move.get("san", book_uci))
            opening_name = str(plan.book_move.get("opening", "Book"))
            summary = f"Book ({opening_name}): {book_san} [{book_uci}]."
            handoff_out = TypedHandoff(
                ply=ply,
                phase="opening_book",
                last_move=book_uci,
                summary=summary,
            )
            wall_ms = round((time.perf_counter() - step_start) * 1000.0, 3)
            record: dict[str, Any] = {
                "mode": "dag",
                "position_id": position_id,
                "ply": ply,
                "fen": fen,
                "source": "opening_book",
                "phase": "opening_book",
                "events": plan.events,
                "active_branches": [],
                "evicted_on_transition": plan.evicted_on_transition,
                "evicted_losing_branches": [],
                "skill_hashes": {},
                "legal_moves": plan.features.legal_moves_uci,
                "handoff_in": handoff_in_dict,
                "handoff_out": handoff_out.to_dict(),
                "branch_results": [],
                "arbiter": {
                    "selected_move": book_uci,
                    "winner_branch": "opening_book",
                    "reason": "opening_book",
                    "escalation_triggered": False,
                    "fallback_used": False,
                    "evicted_losing_branches": [],
                    "valid_candidates": [book_uci],
                    "escalation_tokens_in": 0,
                    "escalation_tokens_out": 0,
                    "escalation_latency_ms": 0.0,
                },
                "selected_move": book_uci,
                "winner_branch": "opening_book",
                "legal_on_first_try": True,
                "fallback_used": False,
                "escalation_triggered": False,
                "tokens_in_total": 0,
                "tokens_out_total": 0,
                "peak_tokens_in_branch": 0,
                "wall_clock_ms": wall_ms,
                "book_entry": plan.book_move,
            }
            return record, handoff_out

        # Parallel fan-out across active branches with strict isolation checks.
        branch_ids = list(plan.active_branches)
        stage_cfg: dict[str, Any] | None = None
        escalation_enabled = True
        if self.stage_configs is not None:
            stage_cfg = dict(self.stage_configs.get(plan.phase, {}))
            max_b = max(1, int(stage_cfg.get("max_branches", len(branch_ids))))
            truncated = branch_ids[:max_b]
            if plan.features.in_check and "tactics_forcing" in branch_ids and "tactics_forcing" not in truncated:
                truncated = [*truncated[:-1], "tactics_forcing"]
            branch_ids = truncated
            esc_cfg = self.stage_configs.get("escalation", {})
            escalation_enabled = bool(esc_cfg.get("enabled", True))
            if "confidence_gap" in esc_cfg:
                self.arbiter.confidence_gap_threshold = float(esc_cfg["confidence_gap"])

        branch_contexts: dict[str, str] = {}

        def _invoke_branch(bid: str) -> BranchResult:
            # Exclude both transition-evicted skills and sibling active branches from this frame.
            isolated_out_ids = set(plan.evicted_on_transition) | {
                other for other in branch_ids if other != bid
            }
            evicted_skills = {
                sid: self.router.skill_texts[sid]
                for sid in isolated_out_ids
                if sid in self.router.skill_texts
            }
            evicted_hashes = {
                sid: self.router.skill_hashes[sid]
                for sid in isolated_out_ids
                if sid in self.router.skill_hashes
            }
            if stage_cfg is not None:
                board_ctx = format_stage_context(fen, plan.phase, bid, stage_cfg)
            else:
                default_dag_cfg = {
                    "include_forcing": True,
                    "use_combo_graph": True,
                    "use_historical_motifs": True,
                    "use_middlegame_patterns": True,
                    "use_endgame_patterns": True,
                    "combo_max_branches": 5,
                }
                board_ctx = format_stage_context(fen, plan.phase, bid, default_dag_cfg)
            branch_contexts[bid] = board_ctx
            return run_single_branch(
                client=self.client,
                config=self.config,
                branch_id=bid,
                skill_text=self.router.skill_texts[bid],
                skill_hash=self.router.skill_hashes[bid],
                fen=fen,
                legal_moves=plan.features.legal_moves_uci,
                handoff_in=handoff_in,
                evicted_skills=evicted_skills,
                evicted_hashes=evicted_hashes,
                board_context=board_ctx,
            )

        cascade_cfg = (self.stage_configs or {}).get("cascade_early_exit", {})
        cascade_early_exit = False
        skipped_cascade_branches: list[str] = []

        if cascade_cfg.get("enabled") and len(branch_ids) > 1:
            if (plan.features.in_check or plan.features.has_forcing_moves) and "tactics_forcing" in branch_ids:
                primary_id = "tactics_forcing"
            elif plan.phase == "endgame" and "endgame_conversion" in branch_ids:
                primary_id = "endgame_conversion"
            else:
                primary_id = branch_ids[0]

            primary_res = _invoke_branch(primary_id)
            thresh = float(cascade_cfg.get("confidence_threshold", 0.90))
            if (
                primary_res.legal_on_first_try
                and not primary_res.fallback_used
                and primary_res.confidence >= thresh
            ):
                branch_results = [primary_res]
                cascade_early_exit = True
                skipped_cascade_branches = [b for b in branch_ids if b != primary_id]
            else:
                rest_ids = [b for b in branch_ids if b != primary_id]
                with ThreadPoolExecutor(max_workers=max(1, len(rest_ids))) as pool:
                    futures = [pool.submit(_invoke_branch, bid) for bid in rest_ids]
                    branch_results = [primary_res, *(fut.result() for fut in futures)]
        else:
            with ThreadPoolExecutor(max_workers=max(1, len(branch_ids))) as pool:
                futures = [pool.submit(_invoke_branch, bid) for bid in branch_ids]
                branch_results = [fut.result() for fut in futures]

        esc_fn = (
            (lambda f, ch: self.client.escalate(f, ch, model=self.config.escalation_model, ply=ply, stage_cfg=stage_cfg))
            if escalation_enabled
            else None
        )
        refuted_moves: set[str] = set()
        verified_moves: set[str] = set()
        if stage_cfg is None or stage_cfg.get("use_combo_graph"):
            max_b = int(stage_cfg.get("combo_max_branches", 5)) if stage_cfg else 5
            cg = build_combination_graph(fen, max_branches=max_b)
            # Only hard-filter moves that allow forced mate; material-only swings stay advisory so sound sacrifices are never blocked.
            refuted_moves = {
                str(n["move"])
                for n in cg.get("refuted_forcing", [])
                if "allows_mate" in (n.get("tags") or ())
            }
            verified_moves = {str(n["move"]) for n in cg.get("verified_wins", [])}

        decision = self.arbiter.decide(
            fen=fen,
            branch_results=branch_results,
            in_check=plan.features.in_check,
            escalation_fn=esc_fn,
            refuted_moves=refuted_moves,
            verified_moves=verified_moves,
        )

        # Aggregate tokens and latency.
        branch_tokens_in = sum(b.tokens_in for b in branch_results)
        branch_tokens_out = sum(b.tokens_out for b in branch_results)
        tokens_in_total = branch_tokens_in + decision.escalation_tokens_in
        tokens_out_total = branch_tokens_out + decision.escalation_tokens_out
        peak_tokens_in_branch = max((b.tokens_in for b in branch_results), default=0)

        # Build compact sanitized handoff for the next ply.
        winner_result = next(
            (b for b in branch_results if b.branch_id == decision.winner_branch),
            None,
        )
        raw_summary = (
            f"{decision.selected_move} via {decision.reason}: {winner_result.plan}"
            if winner_result is not None
            else f"{decision.selected_move} via {decision.reason}."
        )
        # Sanitize all skill IDs and hashes from the compact handoff so no branch ID leaks forward.
        all_skill_ids = set(self.router.skill_texts.keys())
        all_skill_hashes = list(self.router.skill_hashes.values())
        clean_summary = sanitize_handoff_summary(raw_summary, all_skill_ids, all_skill_hashes)
        handoff_out = TypedHandoff(
            ply=ply,
            phase=plan.phase,
            last_move=decision.selected_move,
            summary=clean_summary,
        )

        legal_on_first_try = bool(winner_result.legal_on_first_try) if winner_result else False
        if decision.winner_branch == "escalation" and not decision.fallback_used:
            legal_on_first_try = all(b.legal_on_first_try for b in branch_results)

        wall_ms = round((time.perf_counter() - step_start) * 1000.0, 3)
        record = {
            "mode": "dag",
            "position_id": position_id,
            "ply": ply,
            "fen": fen,
            "source": "dag_llm",
            "phase": plan.phase,
            "events": plan.events,
            "active_branches": branch_ids,
            "evicted_on_transition": plan.evicted_on_transition,
            "evicted_losing_branches": decision.evicted_losing_branches,
            "skill_hashes": plan.skill_hashes,
            "legal_moves": plan.features.legal_moves_uci,
            "handoff_in": handoff_in_dict,
            "handoff_out": handoff_out.to_dict(),
            "branch_results": [b.to_dict() for b in branch_results],
            "arbiter": decision.to_dict(),
            "selected_move": decision.selected_move,
            "winner_branch": decision.winner_branch,
            "legal_on_first_try": legal_on_first_try,
            "fallback_used": decision.fallback_used or any(b.fallback_used for b in branch_results if b.branch_id == decision.winner_branch),
            "escalation_triggered": decision.escalation_triggered,
            "tokens_in_total": tokens_in_total,
            "tokens_out_total": tokens_out_total,
            "peak_tokens_in_branch": peak_tokens_in_branch,
            "cascade_early_exit": cascade_early_exit,
            "skipped_cascade_branches": skipped_cascade_branches,
            "board_contexts": branch_contexts,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "stage_config": stage_cfg or {},
            "wall_clock_ms": wall_ms,
        }
        return record, handoff_out

    def run_flat_step(
        self,
        fen: str,
        ply: int,
        handoff_in: TypedHandoff | None = None,
        position_id: str = "",
        board_context_override: str | None = None,
    ) -> tuple[dict[str, Any], TypedHandoff]:
        step_start = time.perf_counter()
        features = extract_features(fen, ply=ply)
        all_skill_ids = sorted(self.router.skill_texts.keys())
        phase_groups = [
            ("Phase 1: Opening", ("opening_principles", "open_game", "semi_open_game", "closed_center", "anti_gambit_tactics")),
            ("Phase 2: Middlegame", ("middlegame_attack", "single_queen_asymmetry", "queenless_play")),
            ("Phase 3: Endgame", ("endgame_conversion", "opposite_bishops")),
            ("Phase 4: Tactics", ("tactics_forcing",)),
        ]
        sections: list[str] = [
            "# CHESS SKILL PLAYBOOK (STRUCTURED MONOLITH)",
            "Select and apply ONLY the section matching the current position phase.",
        ]
        used: set[str] = set()
        for heading, group_ids in phase_groups:
            group_blocks = [
                f"## {sid}\n{self.router.skill_texts[sid]}"
                for sid in group_ids
                if sid in self.router.skill_texts
            ]
            if group_blocks:
                sections.append(f"# {heading}\n" + "\n\n".join(group_blocks))
                used.update(group_ids)
        remaining = [f"## {sid}\n{self.router.skill_texts[sid]}" for sid in all_skill_ids if sid not in used]
        if remaining:
            sections.append("# Additional Skills\n" + "\n\n".join(remaining))
        combined_skills = "\n\n".join(sections)

        branch_res = run_single_branch(
            client=self.client,
            config=self.config,
            branch_id="flat",
            skill_text=combined_skills,
            skill_hash="sha256:all_skills_flat",
            fen=fen,
            legal_moves=features.legal_moves_uci,
            handoff_in=handoff_in,
            evicted_skills={},
            evicted_hashes={},
            board_context=board_context_override if board_context_override is not None else format_board_summary(fen, include_forcing=True),
        )

        phase = (
            "endgame"
            if features.piece_count <= 10
            or (features.queens_count == 0 and features.non_pawn_king_count <= 4)
            else "opening"
            if ply <= 12
            else "middlegame"
        )
        handoff_out = TypedHandoff(
            ply=ply,
            phase=phase,
            last_move=branch_res.move,
            summary=f"{branch_res.move} via flat_llm: {branch_res.plan}",
        )
        wall_ms = round((time.perf_counter() - step_start) * 1000.0, 3)
        record: dict[str, Any] = {
            "mode": "flat",
            "position_id": position_id,
            "ply": ply,
            "fen": fen,
            "source": "flat_llm",
            "phase": phase,
            "events": [],
            "active_branches": all_skill_ids,
            "evicted_on_transition": [],
            "evicted_losing_branches": [],
            "skill_hashes": dict(self.router.skill_hashes),
            "legal_moves": features.legal_moves_uci,
            "handoff_in": handoff_in.to_dict() if handoff_in else None,
            "handoff_out": handoff_out.to_dict(),
            "branch_results": [branch_res.to_dict()],
            "arbiter": {
                "selected_move": branch_res.move,
                "winner_branch": "flat",
                "reason": "flat_single_call",
                "escalation_triggered": False,
                "fallback_used": branch_res.fallback_used,
                "evicted_losing_branches": [],
                "valid_candidates": [branch_res.move] if not branch_res.fallback_used else [],
                "escalation_tokens_in": 0,
                "escalation_tokens_out": 0,
                "escalation_latency_ms": 0.0,
            },
            "selected_move": branch_res.move,
            "winner_branch": "flat",
            "legal_on_first_try": branch_res.legal_on_first_try,
            "fallback_used": branch_res.fallback_used,
            "escalation_triggered": False,
            "tokens_in_total": branch_res.tokens_in,
            "tokens_out_total": branch_res.tokens_out,
            "peak_tokens_in_branch": branch_res.tokens_in,
            "wall_clock_ms": wall_ms,
        }
        return record, handoff_out

    def run_custom_skill_step(
        self,
        fen: str,
        ply: int,
        skill_ids: list[str],
        mode_label: str,
        handoff_in: TypedHandoff | None = None,
        position_id: str = "",
    ) -> tuple[dict[str, Any], TypedHandoff]:
        """Run a single LLM call with an explicit subset of skills (e.g. [] or ['tactics_forcing'])."""
        step_start = time.perf_counter()
        features = extract_features(fen, ply=ply)
        valid_ids = [sid for sid in skill_ids if sid in self.router.skill_texts]
        if valid_ids:
            combined_skills = "\n\n".join(self.router.skill_texts[sid] for sid in valid_ids)
        else:
            combined_skills = "No external skill checklist provided. Use your own chess judgment."

        include_forcing = "tactics_forcing" in valid_ids or "anti_gambit_tactics" in valid_ids
        branch_res = run_single_branch(
            client=self.client,
            config=self.config,
            branch_id=mode_label,
            skill_text=combined_skills,
            skill_hash=f"sha256:custom_{mode_label}",
            fen=fen,
            legal_moves=features.legal_moves_uci,
            handoff_in=handoff_in,
            evicted_skills={},
            evicted_hashes={},
            board_context=format_board_summary(fen, include_forcing=include_forcing),
        )

        phase = (
            "endgame"
            if features.piece_count <= 10
            else "opening"
            if ply <= 12
            else "middlegame"
        )
        handoff_out = TypedHandoff(
            ply=ply,
            phase=phase,
            last_move=branch_res.move,
            summary=f"{branch_res.move} via {mode_label}: {branch_res.plan}",
        )
        wall_ms = round((time.perf_counter() - step_start) * 1000.0, 3)
        record: dict[str, Any] = {
            "mode": mode_label,
            "position_id": position_id,
            "ply": ply,
            "fen": fen,
            "source": f"{mode_label}_llm",
            "phase": phase,
            "events": [],
            "active_branches": valid_ids,
            "evicted_on_transition": [],
            "evicted_losing_branches": [],
            "skill_hashes": {sid: self.router.skill_hashes[sid] for sid in valid_ids},
            "legal_moves": features.legal_moves_uci,
            "handoff_in": handoff_in.to_dict() if handoff_in else None,
            "handoff_out": handoff_out.to_dict(),
            "branch_results": [branch_res.to_dict()],
            "arbiter": {
                "selected_move": branch_res.move,
                "winner_branch": mode_label,
                "reason": "single_call",
                "escalation_triggered": False,
                "fallback_used": branch_res.fallback_used,
                "evicted_losing_branches": [],
                "valid_candidates": [branch_res.move] if not branch_res.fallback_used else [],
                "escalation_tokens_in": 0,
                "escalation_tokens_out": 0,
                "escalation_latency_ms": 0.0,
            },
            "selected_move": branch_res.move,
            "winner_branch": mode_label,
            "legal_on_first_try": branch_res.legal_on_first_try,
            "fallback_used": branch_res.fallback_used,
            "escalation_triggered": False,
            "tokens_in_total": branch_res.tokens_in,
            "tokens_out_total": branch_res.tokens_out,
            "peak_tokens_in_branch": branch_res.tokens_in,
            "wall_clock_ms": wall_ms,
        }
        return record, handoff_out

    def run_router_only_step(
        self,
        fen: str,
        ply: int,
        move_history: list[str] | None = None,
        handoff_in: TypedHandoff | None = None,
        position_id: str = "",
    ) -> tuple[dict[str, Any], TypedHandoff]:
        """Select 1 routed micro-skill and make 1 LLM call (no parallel branches or arbiter)."""
        step_start = time.perf_counter()
        plan = self.router.plan(fen=fen, ply=ply, move_history=move_history)
        handoff_in_dict = handoff_in.to_dict() if handoff_in else None

        if plan.book_move is not None:
            rec, handoff_out = self.run_dag_step(
                fen=fen,
                ply=ply,
                move_history=move_history,
                handoff_in=handoff_in,
                position_id=position_id,
            )
            rec["mode"] = "router_only"
            return rec, handoff_out

        bid = (
            "tactics_forcing"
            if (plan.features.in_check and "tactics_forcing" in plan.active_branches)
            else plan.active_branches[0]
        )
        isolated_out_ids = set(self.router.skill_texts.keys()) - {bid}
        evicted_skills = {sid: self.router.skill_texts[sid] for sid in isolated_out_ids}
        evicted_hashes = {
            sid: self.router.skill_hashes[sid]
            for sid in isolated_out_ids
            if sid in self.router.skill_hashes
        }
        stage_cfg = (
            dict(self.stage_configs.get(plan.phase, {}))
            if self.stage_configs is not None
            else {
                "include_forcing": True,
                "use_combo_graph": True,
                "use_historical_motifs": True,
                "use_middlegame_patterns": True,
                "use_endgame_patterns": True,
                "combo_max_branches": 5,
            }
        )
        board_ctx = format_stage_context(fen, plan.phase, bid, stage_cfg)
        branch_res = run_single_branch(
            client=self.client,
            config=self.config,
            branch_id=bid,
            skill_text=self.router.skill_texts[bid],
            skill_hash=self.router.skill_hashes[bid],
            fen=fen,
            legal_moves=plan.features.legal_moves_uci,
            handoff_in=handoff_in,
            evicted_skills=evicted_skills,
            evicted_hashes=evicted_hashes,
            board_context=board_ctx,
        )
        handoff_out = TypedHandoff(
            ply=ply,
            phase=plan.phase,
            last_move=branch_res.move,
            summary=f"{branch_res.move} via router_only({bid}): {branch_res.plan}",
        )
        wall_ms = round((time.perf_counter() - step_start) * 1000.0, 3)
        record: dict[str, Any] = {
            "mode": "router_only",
            "position_id": position_id,
            "ply": ply,
            "fen": fen,
            "source": "router_only_llm",
            "phase": plan.phase,
            "events": plan.events,
            "active_branches": [bid],
            "evicted_on_transition": plan.evicted_on_transition,
            "evicted_losing_branches": [],
            "skill_hashes": {bid: self.router.skill_hashes[bid]},
            "legal_moves": plan.features.legal_moves_uci,
            "handoff_in": handoff_in_dict,
            "handoff_out": handoff_out.to_dict(),
            "branch_results": [branch_res.to_dict()],
            "arbiter": {
                "selected_move": branch_res.move,
                "winner_branch": bid,
                "reason": "router_only_single_call",
                "escalation_triggered": False,
                "fallback_used": branch_res.fallback_used,
                "evicted_losing_branches": [],
                "valid_candidates": [branch_res.move] if not branch_res.fallback_used else [],
                "escalation_tokens_in": 0,
                "escalation_tokens_out": 0,
                "escalation_latency_ms": 0.0,
            },
            "selected_move": branch_res.move,
            "winner_branch": bid,
            "legal_on_first_try": branch_res.legal_on_first_try,
            "fallback_used": branch_res.fallback_used,
            "escalation_triggered": False,
            "tokens_in_total": branch_res.tokens_in,
            "tokens_out_total": branch_res.tokens_out,
            "peak_tokens_in_branch": branch_res.tokens_in,
            "wall_clock_ms": wall_ms,
        }
        return record, handoff_out

    def run_graph_auto_override_step(
        self,
        fen: str,
        ply: int,
        move_history: list[str] | None = None,
        handoff_in: TypedHandoff | None = None,
        position_id: str = "",
    ) -> tuple[dict[str, Any], TypedHandoff]:
        """Execute verified tactical graph wins directly (0 LLM tokens); fall back to DAG otherwise."""
        step_start = time.perf_counter()
        plan = self.router.plan(fen=fen, ply=ply, move_history=move_history)
        handoff_in_dict = handoff_in.to_dict() if handoff_in else None

        if plan.book_move is None:
            cg = build_combination_graph(fen, max_branches=5)
            legal_set = set(plan.features.legal_moves_uci)
            verified = [n for n in cg.get("verified_wins", []) if str(n.get("move", "")) in legal_set]
            if verified:
                win_move = str(verified[0]["move"])
                handoff_out = TypedHandoff(
                    ply=ply,
                    phase=plan.phase,
                    last_move=win_move,
                    summary=f"{win_move} via verified_win_override.",
                )
                wall_ms = round((time.perf_counter() - step_start) * 1000.0, 3)
                record: dict[str, Any] = {
                    "mode": "graph_auto_override",
                    "position_id": position_id,
                    "ply": ply,
                    "fen": fen,
                    "source": "graph_auto_override",
                    "phase": plan.phase,
                    "events": plan.events,
                    "active_branches": [],
                    "evicted_on_transition": plan.evicted_on_transition,
                    "evicted_losing_branches": [],
                    "skill_hashes": {},
                    "legal_moves": plan.features.legal_moves_uci,
                    "handoff_in": handoff_in_dict,
                    "handoff_out": handoff_out.to_dict(),
                    "branch_results": [],
                    "arbiter": {
                        "selected_move": win_move,
                        "winner_branch": "graph_auto_override",
                        "reason": "verified_win_override",
                        "escalation_triggered": False,
                        "fallback_used": False,
                        "evicted_losing_branches": [],
                        "valid_candidates": [win_move],
                        "escalation_tokens_in": 0,
                        "escalation_tokens_out": 0,
                        "escalation_latency_ms": 0.0,
                    },
                    "selected_move": win_move,
                    "winner_branch": "graph_auto_override",
                    "legal_on_first_try": True,
                    "fallback_used": False,
                    "escalation_triggered": False,
                    "tokens_in_total": 0,
                    "tokens_out_total": 0,
                    "peak_tokens_in_branch": 0,
                    "wall_clock_ms": wall_ms,
                }
                return record, handoff_out

        rec, handoff_out = self.run_dag_step(
            fen=fen,
            ply=ply,
            move_history=move_history,
            handoff_in=handoff_in,
            position_id=position_id,
        )
        rec["mode"] = "graph_auto_override"
        return rec, handoff_out

    def run_positions(
        self,
        positions: list[dict[str, Any]],
        mode: str = "dag",
        trace_path: str | Path | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        supported_modes = (
            "dag",
            "dag_no_tools",
            "router_only",
            "graph_auto_override",
            "flat",
            "flat_with_tools",
            "flat_with_graph",
            "no_skill",
            "random_skill",
        )
        if mode not in supported_modes:
            raise ValueError(f"Unsupported mode: {mode!r} (expected one of {supported_modes})")

        self.router.reset()
        handoff: TypedHandoff | None = None
        last_pos_id: str | None = None
        last_game_id: str | None = None
        last_ply: int | None = None
        records: list[dict[str, Any]] = []
        run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        writer = TraceWriter(trace_path) if trace_path is not None else None
        try:
            for pos in positions:
                pos_id = str(pos.get("id", f"ply_{int(pos['ply'])}"))
                game_id = str(pos.get("game_id", "")) or None
                ply = int(pos["ply"])
                # Reset router on explicit reset_router=True, game_id change, non-monotonic ply, or distinct puzzle when omitted.
                if (
                    pos.get("reset_router") is True
                    or (game_id is not None and last_game_id is not None and game_id != last_game_id)
                    or (last_ply is not None and ply <= last_ply)
                    or (pos.get("reset_router") is None and last_pos_id is not None and pos_id != last_pos_id)
                ):
                    self.router.reset()
                    handoff = None
                elif last_ply is not None and ply != last_ply + 1:
                    handoff = None
                last_pos_id = pos_id
                last_game_id = game_id
                last_ply = ply
                fen = str(pos["fen"])
                move_history = pos.get("move_history")

                if mode == "dag":
                    rec, handoff = self.run_dag_step(
                        fen=fen,
                        ply=ply,
                        move_history=move_history,
                        handoff_in=handoff,
                        position_id=pos_id,
                    )
                elif mode == "router_only":
                    rec, handoff = self.run_router_only_step(
                        fen=fen,
                        ply=ply,
                        move_history=move_history,
                        handoff_in=handoff,
                        position_id=pos_id,
                    )
                elif mode == "graph_auto_override":
                    rec, handoff = self.run_graph_auto_override_step(
                        fen=fen,
                        ply=ply,
                        move_history=move_history,
                        handoff_in=handoff,
                        position_id=pos_id,
                    )
                elif mode == "dag_no_tools":
                    saved_cfgs = self.stage_configs
                    no_tools_cfg = {"include_forcing": False, "use_combo_graph": False, "use_motifs": False}
                    self.stage_configs = {"opening": no_tools_cfg, "middlegame": no_tools_cfg, "endgame": no_tools_cfg}
                    saved_book = dict(self.router.opening_book)
                    saved_book4 = dict(self.router._opening_book_4field)
                    self.router.opening_book.clear()
                    self.router._opening_book_4field.clear()
                    try:
                        rec, handoff = self.run_dag_step(
                            fen=fen,
                            ply=ply,
                            move_history=move_history,
                            handoff_in=handoff,
                            position_id=pos_id,
                        )
                    finally:
                        self.stage_configs = saved_cfgs
                        self.router.opening_book.update(saved_book)
                        self.router._opening_book_4field.update(saved_book4)
                    rec["mode"] = "dag_no_tools"
                elif mode in ("flat_with_tools", "flat_with_graph"):
                    feats = extract_features(fen, ply=ply, move_history=move_history)
                    book_hit = self.router._lookup_book_move(fen, feats.legal_moves_uci) if hasattr(self.router, "_lookup_book_move") else None
                    if book_hit is not None:
                        rec, handoff = self.run_dag_step(fen=fen, ply=ply, move_history=move_history, handoff_in=handoff, position_id=pos_id)
                        rec["mode"] = mode
                    else:
                        tools_phase = classify_game_phase(feats, ply)
                        use_graph = mode == "flat_with_graph"
                        tools_ctx = format_stage_context(
                            fen,
                            tools_phase,
                            "tactics_forcing",
                            {
                                "include_forcing": True,
                                "use_combo_graph": use_graph,
                                "use_historical_motifs": True,
                                "use_middlegame_patterns": use_graph,
                                "use_endgame_patterns": use_graph,
                                "combo_max_branches": 5,
                            },
                        )
                        if use_graph:
                            tools_ctx += (
                                '\nBacktracking requirement: include "execution_path": '
                                '["<section_or_motif_used>", ...] in your JSON output listing the '
                                'playbook sections and combo motifs you followed.'
                            )
                        rec, handoff = self.run_flat_step(
                            fen=fen,
                            ply=ply,
                            handoff_in=handoff,
                            position_id=pos_id,
                            board_context_override=tools_ctx,
                        )
                        rec["mode"] = mode
                        if use_graph:
                            brs = rec.get("branch_results") or []
                            rec["execution_path"] = list(brs[0].get("execution_path", [])) if brs else []
                elif mode == "no_skill":
                    rec, handoff = self.run_custom_skill_step(
                        fen=fen,
                        ply=ply,
                        skill_ids=[],
                        mode_label="no_skill",
                        handoff_in=handoff,
                        position_id=pos_id,
                    )
                elif mode == "random_skill":
                    import random

                    rng = random.Random(f"{pos_id}:{ply}")
                    rand_id = rng.choice(sorted(self.router.skill_texts.keys()))
                    rec, handoff = self.run_custom_skill_step(
                        fen=fen,
                        ply=ply,
                        skill_ids=[rand_id],
                        mode_label="random_skill",
                        handoff_in=handoff,
                        position_id=pos_id,
                    )
                else:
                    rec, handoff = self.run_flat_step(
                        fen=fen,
                        ply=ply,
                        handoff_in=handoff,
                        position_id=pos_id,
                    )
                rec["run_id"] = run_id
                if "game_type" not in rec:
                    rec_feats = extract_features(fen, ply=ply, move_history=move_history)
                    rec["game_type"] = classify_game_type(rec_feats, ply)
                records.append(rec)
                if writer is not None:
                    writer.write(rec)
        finally:
            if writer is not None:
                writer.close()
        return records

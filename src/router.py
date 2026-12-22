"""Deterministic feature-gated DAG router with skill eviction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from src.features import BoardFeatures, extract_features, is_endgame_features


def compute_skill_hash(skill_text: str) -> str:
    """Return canonical sha256:<hex> digest for a SKILL.md body."""
    digest = hashlib.sha256(skill_text.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def normalize_fen_key(fen: str) -> str:
    """Return the first four FEN fields (placement, turn, castling, en passant)."""
    return " ".join(fen.strip().split()[:4])


@dataclass
class RoutePlan:
    """Routing decision for a single ply."""

    ply: int
    phase: str
    features: BoardFeatures
    book_move: dict[str, str] | None
    events: list[str]
    active_branches: list[str]
    evicted_on_transition: list[str]
    skill_hashes: dict[str, str]
    evicted_skill_hashes: dict[str, str]


class Router:
    """Stateful deterministic router tracking transitions across consecutive plies."""

    def __init__(
        self,
        skills_dir: Path | str,
        opening_book_path: Path | str,
        *,
        use_opening_book: bool = True,
    ) -> None:
        self.skills_dir = Path(skills_dir)
        self.opening_book_path = Path(opening_book_path)
        self.use_opening_book = use_opening_book

        self.skill_texts: dict[str, str] = {}
        self.skill_hashes: dict[str, str] = {}
        self._load_skills()

        self.opening_book: dict[str, dict[str, str]] = {}
        self._opening_book_4field: dict[str, dict[str, str]] = {}
        self._load_opening_book()

        self.prev_features: BoardFeatures | None = None
        self.prev_branches: list[str] = []
        self.exited_opening: bool = False

    def _load_skills(self) -> None:
        for path in sorted(self.skills_dir.glob("*.SKILL.md")):
            skill_id = path.name.removesuffix(".SKILL.md")
            text = path.read_text(encoding="utf-8")
            self.skill_texts[skill_id] = text
            self.skill_hashes[skill_id] = compute_skill_hash(text)

    def _load_opening_book(self) -> None:
        if not self.opening_book_path.exists():
            return
        raw = json.loads(self.opening_book_path.read_text(encoding="utf-8"))
        for fen, entry in raw.items():
            self.opening_book[fen] = dict(entry)
            self._opening_book_4field[normalize_fen_key(fen)] = dict(entry)

    def reset(self) -> None:
        """Reset transition state for a new game or isolated test segment."""
        self.prev_features = None
        self.prev_branches = []
        self.exited_opening = False

    def _lookup_book_move(self, fen: str, legal_moves_uci: list[str]) -> dict[str, str] | None:
        entry = self.opening_book.get(fen)
        if entry is None:
            entry = self._opening_book_4field.get(normalize_fen_key(fen))
        if entry is None:
            return None
        if entry.get("uci") not in legal_moves_uci:
            return None
        return dict(entry)

    def plan(
        self,
        fen: str,
        ply: int,
        move_history: list[str] | None = None,
    ) -> RoutePlan:
        """Compute RoutePlan and update transition state."""
        features = extract_features(fen, ply=ply, move_history=move_history)

        book_move = (
            self._lookup_book_move(fen, features.legal_moves_uci)
            if self.use_opening_book
            else None
        )
        if book_move is not None:
            evicted = list(self.prev_branches)
            evicted_hashes = {s: self.skill_hashes[s] for s in evicted if s in self.skill_hashes}
            self.prev_features = features
            self.prev_branches = []
            return RoutePlan(
                ply=ply,
                phase="opening_book",
                features=features,
                book_move=book_move,
                events=[],
                active_branches=[],
                evicted_on_transition=evicted,
                skill_hashes={},
                evicted_skill_hashes=evicted_hashes,
            )

        events: list[str] = []
        if hasattr(self, "prev_ply") and self.prev_ply is not None and ply < self.prev_ply:
            self.exited_opening = False
        self.prev_ply = ply
        in_endgame = is_endgame_features(features)
        prev_in_endgame = self.prev_features is not None and is_endgame_features(self.prev_features)

        if not self.exited_opening and (
            ply > 12 or features.both_castled or in_endgame or features.queens_count < 2
        ):
            events.append("exited_opening")
            self.exited_opening = True

        if self.prev_features is not None:
            if self.prev_features.queens_count == 2 and features.queens_count == 1:
                events.append("single_queen_asymmetry")
            elif self.prev_features.queens_count >= 1 and features.queens_count == 0:
                events.append("queens_traded")

        if features.opposite_colored_bishops and (
            self.prev_features is None or not self.prev_features.opposite_colored_bishops
        ):
            events.append("opposite_bishops_detected")

        if in_endgame and not prev_in_endgame:
            events.append("entered_endgame")

        want_tactics = features.in_check or features.has_forcing_moves or not in_endgame

        if in_endgame:
            phase = "endgame"
            active = ["endgame_conversion"]
            if features.opposite_colored_bishops:
                active.append("opposite_bishops")
            if want_tactics:
                active.append("tactics_forcing")
        elif not self.exited_opening:
            phase = "opening"
            active = ["opening_principles"]
            if features.has_early_queen_or_gambit_hint:
                active.append("anti_gambit_tactics")
            elif features.opening_family == "open":
                active.append("open_game")
            elif features.opening_family == "semi_open":
                active.append("semi_open_game")
            elif features.opening_family == "closed":
                active.append("closed_center")
            if want_tactics:
                active.append("tactics_forcing")
        else:
            phase = "middlegame"
            if features.queens_count == 2:
                base = "middlegame_attack"
            elif features.queens_count == 1:
                base = "single_queen_asymmetry"
            else:
                base = "queenless_play"
            active = [base]
            if features.piece_count <= 12 and features.queens_count <= 1:
                active.append("endgame_conversion")
            if features.opposite_colored_bishops:
                active.append("opposite_bishops")
            if want_tactics:
                active.append("tactics_forcing")

        # Keep only loaded skills and preserve deterministic order.
        active = [s for s in active if s in self.skill_texts]
        evicted = [s for s in self.prev_branches if s not in active]
        active_hashes = {s: self.skill_hashes[s] for s in active}
        evicted_hashes = {s: self.skill_hashes[s] for s in evicted if s in self.skill_hashes}

        self.prev_features = features
        self.prev_branches = list(active)

        return RoutePlan(
            ply=ply,
            phase=phase,
            features=features,
            book_move=None,
            events=events,
            active_branches=active,
            evicted_on_transition=evicted,
            skill_hashes=active_hashes,
            evicted_skill_hashes=evicted_hashes,
        )

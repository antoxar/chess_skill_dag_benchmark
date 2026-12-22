"""Deterministic board feature extraction built on python-chess."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import chess

_WHITE_CASTLED_SQUARES = frozenset({chess.G1, chess.H1, chess.C1, chess.B1})
_BLACK_CASTLED_SQUARES = frozenset({chess.G8, chess.H8, chess.C8, chess.B8})


@dataclass(frozen=True)
class BoardFeatures:
    """Extracted structural and tactical features for a single chess position."""

    queens_count: int
    white_queens: int
    black_queens: int
    piece_count: int
    in_check: bool
    opposite_colored_bishops: bool
    both_castled: bool
    opening_family: str  # open | semi_open | closed | unknown
    has_early_queen_or_gambit_hint: bool
    legal_moves_uci: list[str]
    non_pawn_king_count: int = 0
    has_forcing_moves: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _square_color(square: chess.Square) -> int:
    """Return 0 for dark square, 1 for light square."""
    return (chess.square_file(square) + chess.square_rank(square)) % 2


def _has_opposite_colored_bishops(board: chess.Board) -> bool:
    white_bishops = list(board.pieces(chess.BISHOP, chess.WHITE))
    black_bishops = list(board.pieces(chess.BISHOP, chess.BLACK))
    if len(white_bishops) != 1 or len(black_bishops) != 1:
        return False
    return _square_color(white_bishops[0]) != _square_color(black_bishops[0])


def _are_both_castled(board: chess.Board) -> bool:
    if board.castling_rights != 0:
        return False
    white_king = board.king(chess.WHITE)
    black_king = board.king(chess.BLACK)
    if white_king is None or black_king is None:
        return False
    return white_king in _WHITE_CASTLED_SQUARES and black_king in _BLACK_CASTLED_SQUARES


def _normalize_history(move_history: list[str] | None) -> list[str]:
    if not move_history:
        return []
    return [m.strip() for m in move_history if m and m.strip()]


def _infer_opening_family(board: chess.Board, move_history: list[str] | None) -> str:
    moves = _normalize_history(move_history)
    if len(moves) >= 2:
        first, second = moves[0], moves[1]
        if first in ("e4", "e2e4"):
            if second in ("e5", "e7e5"):
                return "open"
            if second in ("c5", "c7c5", "e6", "e7e6", "c6", "c7c6", "d6", "d7d6", "g6", "g7g6", "Nf6", "g8f6"):
                return "semi_open"
        if first in ("d4", "d2d4", "c4", "c2c4", "Nf3", "g1f3"):
            return "closed"

    # Deterministic pawn-structure fallback when move_history is omitted.
    wp = board.pieces(chess.PAWN, chess.WHITE)
    bp = board.pieces(chess.PAWN, chess.BLACK)

    e4_w = chess.E4 in wp
    e5_b = chess.E5 in bp
    d4_w = chess.D4 in wp
    d5_b = chess.D5 in bp
    c5_b = chess.C5 in bp
    e6_b = chess.E6 in bp

    if e4_w and e5_b:
        return "open"
    bp = board.pieces(chess.PAWN, chess.BLACK)
    bn = board.pieces(chess.KNIGHT, chess.BLACK)
    semi_open_reply = (
        chess.C5 in bp
        or chess.E6 in bp
        or chess.C6 in bp
        or chess.D6 in bp
        or chess.G6 in bp
        or chess.D5 in bp
        or chess.C6 in bn
        or chess.F6 in bn
    )
    if e4_w and semi_open_reply and not e5_b:
        return "semi_open"
    if d4_w and (d5_b or (chess.G8 not in board.pieces(chess.KNIGHT, chess.BLACK) and chess.F6 in board.pieces(chess.KNIGHT, chess.BLACK))):
        return "closed"
    if chess.C4 in wp and (d5_b or c5_b or e6_b):
        return "closed"
    return "unknown"


def _has_early_queen_or_gambit_hint(board: chess.Board, ply: int) -> bool:
    if ply > 12:
        return False
    piece_count = len(board.piece_map())
    white_queens = list(board.pieces(chess.QUEEN, chess.WHITE))
    black_queens = list(board.pieces(chess.QUEEN, chess.BLACK))

    # Early queen sortie with both queens still on the board.
    if len(white_queens) == 1 and len(black_queens) == 1 and piece_count >= 26:
        if white_queens[0] != chess.D1 or black_queens[0] != chess.D8:
            return True

    # Early pawn imbalance (true gambit: only when side down a pawn does NOT have an immediate recapture).
    white_pawns = len(board.pieces(chess.PAWN, chess.WHITE))
    black_pawns = len(board.pieces(chess.PAWN, chess.BLACK))
    if abs(white_pawns - black_pawns) >= 1 and piece_count >= 28:
        has_immediate_recapture = any(
            board.is_capture(m) and (board.piece_at(m.to_square) is not None)
            for m in board.legal_moves
        )
        if not has_immediate_recapture:
            return True

    # King's Gambit motif (f4 with e4/e5 tension).
    wp = board.pieces(chess.PAWN, chess.WHITE)
    bp = board.pieces(chess.PAWN, chess.BLACK)
    if chess.E4 in wp and chess.F4 in wp and chess.E5 in bp:
        return True

    return False


def format_board_summary(fen: str, include_forcing: bool = False) -> str:
    """Return a deterministic compact board summary (and optional forcing moves) from python-chess."""
    board = chess.Board(fen)
    side = "White" if board.turn == chess.WHITE else "Black"

    piece_order = [
        (chess.KING, "K"),
        (chess.QUEEN, "Q"),
        (chess.ROOK, "R"),
        (chess.BISHOP, "B"),
        (chess.KNIGHT, "N"),
        (chess.PAWN, "P"),
    ]

    def _side_pieces(color: chess.Color) -> str:
        items: list[str] = []
        for ptype, sym in piece_order:
            for sq in sorted(board.pieces(ptype, color)):
                sq_name = chess.square_name(sq)
                items.append(f"{sym}{sq_name}" if ptype != chess.PAWN else sq_name)
        return ", ".join(items)

    opp_color = chess.BLACK if board.turn == chess.WHITE else chess.WHITE
    opp_side = "Black" if board.turn == chess.WHITE else "White"
    lines = [
        f"side_to_move: {side}",
        f"your_pieces ({side}): {_side_pieces(board.turn)} | opponent_pieces ({opp_side}): {_side_pieces(opp_color)}",
    ]

    if include_forcing:
        checks: list[str] = []
        captures: list[str] = []
        for move in sorted(board.legal_moves, key=lambda m: m.uci()):
            uci = move.uci()
            if board.gives_check(move):
                checks.append(f"{uci}({board.san(move)})")
            if board.is_capture(move):
                captures.append(f"{uci}({board.san(move)})")
        lines.append(f"checking_moves: {' '.join(checks) if checks else 'none'}")
        lines.append(f"capturing_moves: {' '.join(captures) if captures else 'none'}")

    return "\n".join(lines)


def extract_features(
    fen: str,
    ply: int = 0,
    move_history: list[str] | None = None,
) -> BoardFeatures:
    """Compute deterministic BoardFeatures from a FEN string."""
    board = chess.Board(fen)
    white_queens = len(board.pieces(chess.QUEEN, chess.WHITE))
    black_queens = len(board.pieces(chess.QUEEN, chess.BLACK))
    legal_moves = list(board.legal_moves)
    legal_moves_uci = sorted(move.uci() for move in legal_moves)
    non_pawn_king_count = sum(
        1 for p in board.piece_map().values() if p.piece_type not in (chess.PAWN, chess.KING)
    )
    has_forcing_moves = any(
        board.gives_check(m) or board.is_capture(m) or m.promotion is not None
        for m in legal_moves
    )

    return BoardFeatures(
        queens_count=white_queens + black_queens,
        white_queens=white_queens,
        black_queens=black_queens,
        piece_count=len(board.piece_map()),
        in_check=board.is_check(),
        opposite_colored_bishops=_has_opposite_colored_bishops(board),
        both_castled=_are_both_castled(board),
        opening_family=_infer_opening_family(board, move_history),
        has_early_queen_or_gambit_hint=_has_early_queen_or_gambit_hint(board, ply),
        legal_moves_uci=legal_moves_uci,
        non_pawn_king_count=non_pawn_king_count,
        has_forcing_moves=has_forcing_moves,
    )


def is_endgame_features(features: BoardFeatures) -> bool:
    """Return True when material count indicates an endgame position."""
    return features.piece_count <= 10 or (
        features.queens_count == 0 and features.non_pawn_king_count <= 4
    )


def classify_game_phase(
    features: BoardFeatures,
    ply: int,
    *,
    exited_opening: bool = False,
) -> str:
    """Classify position phase into 'opening', 'middlegame', or 'endgame'."""
    if is_endgame_features(features):
        return "endgame"
    if not exited_opening and not (
        ply > 12 or features.both_castled or features.queens_count < 2
    ):
        return "opening"
    return "middlegame"


def classify_game_type(
    features: BoardFeatures,
    ply: int,
    *,
    exited_opening: bool = False,
) -> str:
    """Classify position game type: opening | tactical_middlegame | positional_middlegame | endgame."""
    phase = classify_game_phase(features, ply, exited_opening=exited_opening)
    if phase != "middlegame":
        return phase
    if features.in_check or features.has_forcing_moves:
        return "tactical_middlegame"
    return "positional_middlegame"

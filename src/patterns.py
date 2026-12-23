"""Deterministic chess patterns, gated full-reply tactical graph (E1-E3/S1-S4), and historical motifs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess

from src.features import format_board_summary

_MAT_VALUE = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}
_MATE_SCORE = 99.0
_DEFAULT_MOTIFS_PATH = Path(__file__).resolve().parent.parent / "data" / "historical_patterns.json"
_MOTIFS_CACHE: dict[str, list[dict[str, Any]]] = {}


def _piece_label(board: chess.Board, sq: chess.Square) -> str:
    piece = board.piece_at(sq)
    if piece is None:
        return chess.square_name(sq)
    sym = piece.symbol().upper() if piece.piece_type != chess.PAWN else "P"
    return f"{sym}{chess.square_name(sq)}"


def _material_balance(board: chess.Board, perspective: chess.Color) -> float:
    total = 0.0
    for piece in board.piece_map().values():
        val = _MAT_VALUE[piece.piece_type]
        total += val if piece.color == perspective else -val
    return total


def _hanging_for(board: chess.Board, target_color: chess.Color) -> list[str]:
    attacker_color = not target_color
    hanging: list[str] = []
    for sq, piece in board.piece_map().items():
        if piece.color != target_color or piece.piece_type == chess.KING:
            continue
        attackers = len(board.attackers(attacker_color, sq))
        if attackers == 0:
            continue
        defenders = len(board.attackers(target_color, sq))
        if defenders == 0 or attackers > defenders:
            hanging.append(_piece_label(board, sq))
    return sorted(hanging)


def _has_back_rank_weakness(board: chess.Board, color: chess.Color) -> bool:
    king_sq = board.king(color)
    if king_sq is None:
        return False
    back_rank = 0 if color == chess.WHITE else 7
    if chess.square_rank(king_sq) != back_rank:
        return False
    escape_rank = 1 if color == chess.WHITE else 6
    kf = chess.square_file(king_sq)
    enemy = not color
    for f in range(max(0, kf - 1), min(7, kf + 1) + 1):
        sq = chess.square(f, escape_rank)
        occ = board.piece_at(sq)
        if occ is not None and occ.color == color:
            continue
        if not board.is_attacked_by(enemy, sq):
            return False
    return True


def _find_fork_candidates(board: chess.Board, limit: int = 4) -> list[str]:
    side = board.turn
    enemy = not side
    enemy_king = board.king(enemy)
    forks: list[str] = []

    for move in sorted(board.legal_moves, key=lambda m: m.uci()):
        moving_piece = board.piece_at(move.from_square)
        if moving_piece is None or moving_piece.piece_type == chess.KING:
            continue
        board.push(move)
        gives_check = board.is_check()
        targets = 0
        for sq in board.attacks(move.to_square):
            target = board.piece_at(sq)
            if target is None or target.color != enemy or target.piece_type == chess.KING:
                continue
            if _MAT_VALUE[target.piece_type] >= 3.0 or len(board.attackers(enemy, sq)) == 0:
                targets += 1
        board.pop()
        if (gives_check and targets >= 1) or targets >= 2:
            if enemy_king is not None:
                forks.append(f"{move.uci()}({board.san(move)})")
                if len(forks) >= limit:
                    break
    return forks


def detect_middlegame_patterns(fen: str) -> dict[str, Any]:
    """Detect tactical/structural middlegame motifs deterministically via python-chess."""
    board = chess.Board(fen)
    side = board.turn
    enemy = not side

    pinned: list[str] = []
    for sq, piece in board.piece_map().items():
        if piece.piece_type != chess.KING and board.is_pinned(piece.color, sq):
            owner = "W" if piece.color == chess.WHITE else "B"
            pinned.append(f"{owner}:{_piece_label(board, sq)}")

    # Only report open/half-open files when heavy pieces (rooks/queens) exist on the board.
    has_heavy_pieces = any(
        p.piece_type in (chess.ROOK, chess.QUEEN) for p in board.piece_map().values()
    )
    open_files: list[str] = []
    half_open_files: list[str] = []
    if has_heavy_pieces:
        wp = board.pieces(chess.PAWN, chess.WHITE)
        bp = board.pieces(chess.PAWN, chess.BLACK)
        for f in range(8):
            file_name = chess.FILE_NAMES[f]
            has_w = any(chess.square_file(sq) == f for sq in wp)
            has_b = any(chess.square_file(sq) == f for sq in bp)
            if not has_w and not has_b:
                open_files.append(file_name)
            elif (side == chess.WHITE and not has_w and has_b) or (
                side == chess.BLACK and not has_b and has_w
            ):
                half_open_files.append(file_name)

    return {
        "hanging_opponent_pieces": _hanging_for(board, enemy),
        "our_hanging_pieces": _hanging_for(board, side),
        "pinned_pieces": sorted(pinned),
        "fork_candidates": _find_fork_candidates(board),
        "back_rank_weakness": has_heavy_pieces and _has_back_rank_weakness(board, enemy),
        "own_back_rank_weakness": has_heavy_pieces and _has_back_rank_weakness(board, side),
        "open_files": open_files,
        "half_open_files": half_open_files,
        "has_heavy_pieces": has_heavy_pieces,
    }


def detect_endgame_patterns(fen: str) -> dict[str, Any]:
    """Detect passed pawns, square rule, opposition, rook behind passer, and OCB status."""
    board = chess.Board(fen)
    wp = list(board.pieces(chess.PAWN, chess.WHITE))
    bp = list(board.pieces(chess.PAWN, chess.BLACK))

    def _is_passed(sq: chess.Square, color: chess.Color) -> bool:
        sf, sr = chess.square_file(sq), chess.square_rank(sq)
        opp_pawns = bp if color == chess.WHITE else wp
        for osq in opp_pawns:
            of, orank = chess.square_file(osq), chess.square_rank(osq)
            if abs(of - sf) <= 1:
                if (color == chess.WHITE and orank > sr) or (
                    color == chess.BLACK and orank < sr
                ):
                    return False
        return True

    passed_pawns: list[dict[str, Any]] = []
    rook_behind_passer = False
    for color, pawns in ((chess.WHITE, wp), (chess.BLACK, bp)):
        enemy_king = board.king(not color)
        own_rooks = list(board.pieces(chess.ROOK, color))
        opp_rooks = list(board.pieces(chess.ROOK, not color))
        for sq in pawns:
            if not _is_passed(sq, color):
                continue
            rank = chess.square_rank(sq)
            file_ = chess.square_file(sq)
            steps = (7 - rank) if color == chess.WHITE else rank
            promo_sq = chess.square(file_, 7 if color == chess.WHITE else 0)
            in_square = False
            if enemy_king is not None:
                king_dist = chess.square_distance(enemy_king, promo_sq)
                effective_steps = steps if board.turn == color else max(0, steps - 1)
                in_square = king_dist <= effective_steps
            for rsq in own_rooks + opp_rooks:
                if chess.square_file(rsq) == file_:
                    rr = chess.square_rank(rsq)
                    if (color == chess.WHITE and rr < rank) or (color == chess.BLACK and rr > rank):
                        rook_behind_passer = True
            passed_pawns.append(
                {
                    "side": "W" if color == chess.WHITE else "B",
                    "square": chess.square_name(sq),
                    "steps_to_queen": steps,
                    "in_enemy_king_square": in_square,
                }
            )

    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    king_dist = chess.square_distance(wk, bk) if wk is not None and bk is not None else 0
    direct_opposition = False
    if wk is not None and bk is not None:
        df = abs(chess.square_file(wk) - chess.square_file(bk))
        dr = abs(chess.square_rank(wk) - chess.square_rank(bk))
        direct_opposition = (df == 0 and dr == 2) or (dr == 0 and df == 2)

    wb = list(board.pieces(chess.BISHOP, chess.WHITE))
    bb = list(board.pieces(chess.BISHOP, chess.BLACK))
    ocb = False
    if len(wb) == 1 and len(bb) == 1:
        c1 = (chess.square_file(wb[0]) + chess.square_rank(wb[0])) % 2
        c2 = (chess.square_file(bb[0]) + chess.square_rank(bb[0])) % 2
        ocb = c1 != c2

    return {
        "passed_pawns": passed_pawns,
        "king_distance": king_dist,
        "direct_opposition": direct_opposition,
        "rook_behind_passer": rook_behind_passer,
        "opposite_bishops_endgame": ocb,
    }


def _mvv_lva_score(board: chess.Board, move: chess.Move) -> float:
    score = 0.0
    if move.promotion:
        score += 90.0 + _MAT_VALUE.get(move.promotion, 0.0)
    if board.is_capture(move):
        cap = board.piece_at(move.to_square)
        att = board.piece_at(move.from_square)
        cap_v = _MAT_VALUE[cap.piece_type] if cap else 1.0
        att_v = _MAT_VALUE[att.piece_type] if att else 1.0
        score += 10.0 * cap_v - att_v
    return score


def _quiesce_material(
    board: chess.Board,
    root_side: chess.Color,
    root_mat: float,
    depth: int,
    alpha: float,
    beta: float,
    check_plies: int = 1,
) -> float:
    """Capture/promotion-only quiescence search with mate detection and alpha-beta pruning."""
    if board.is_checkmate():
        return -_MATE_SCORE if board.turn == root_side else _MATE_SCORE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    maximizing = board.turn == root_side
    stand_pat = _material_balance(board, root_side) - root_mat

    if not board.is_check():
        if maximizing:
            if stand_pat >= beta:
                return beta
            alpha = max(alpha, stand_pat)
        else:
            if stand_pat <= alpha:
                return alpha
            beta = min(beta, stand_pat)

    if depth <= 0:
        return stand_pat

    if board.is_check():
        moves = sorted(board.legal_moves, key=lambda m: (-_mvv_lva_score(board, m), m.uci()))
    else:
        moves = sorted(
            (
                m
                for m in board.legal_moves
                if board.is_capture(m)
                or m.promotion is not None
                or (maximizing and check_plies > 0 and board.gives_check(m))
            ),
            key=lambda m: (-_mvv_lva_score(board, m), m.uci()),
        )

    if not moves:
        return stand_pat

    if maximizing:
        best = stand_pat if not board.is_check() else -_MATE_SCORE
        for m in moves:
            is_quiet_check = not board.is_check() and not board.is_capture(m) and m.promotion is None and board.gives_check(m)
            next_cp = check_plies - 1 if is_quiet_check else check_plies
            board.push(m)
            val = _quiesce_material(board, root_side, root_mat, depth - 1, alpha, beta, check_plies=next_cp)
            board.pop()
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    best = stand_pat if not board.is_check() else _MATE_SCORE
    for m in moves:
        board.push(m)
        val = _quiesce_material(board, root_side, root_mat, depth - 1, alpha, beta, check_plies=check_plies)
        board.pop()
        if val < best:
            best = val
        if best < beta:
            beta = best
        if alpha >= beta:
            break
    return best


def _is_mate_in_2_forced(board: chess.Board) -> bool:
    """True iff after our m1, EVERY legal opponent reply m2 allows mate-in-1 m3."""
    if not board.legal_moves:
        return False
    for m2 in board.legal_moves:
        board.push(m2)
        found_mate = False
        for m3 in board.legal_moves:
            board.push(m3)
            if board.is_checkmate():
                found_mate = True
            board.pop()
            if found_mate:
                break
        board.pop()
        if not found_mate:
            return False
    return True


def build_combination_graph(
    fen: str,
    max_branches: int = 5,
    quiesce_depth: int = 4,
) -> dict[str, Any]:
    """Build a strictly gated, full-reply minimax + SEE tactical graph (E1-E3 / S1-S4).

    Never assigns swings to quiet moves, always checks ALL legal opponent replies
    (including opponent checkmate), and suppresses material swings in light queenless
    endgames and pawn promotion races.
    """
    board = chess.Board(fen)
    root_side = board.turn
    root_mat = _material_balance(board, root_side)

    queens_count = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(
        board.pieces(chess.QUEEN, chess.BLACK)
    )
    non_pawn_king_count = sum(
        1 for p in board.piece_map().values() if p.piece_type not in (chess.PAWN, chess.KING)
    )
    eg_info = detect_endgame_patterns(fen)
    has_promotion_race = any(p["steps_to_queen"] <= 3 for p in eg_info["passed_pawns"])
    suppress_material_swings = has_promotion_race or (
        queens_count == 0 and non_pawn_king_count <= 4
    )

    # S1: evaluate forcing moves only (check, capture, promotion).
    forcing_moves = sorted(
        (
            m
            for m in board.legal_moves
            if board.gives_check(m) or board.is_capture(m) or m.promotion is not None
        ),
        key=lambda m: (-_mvv_lva_score(board, m), -int(board.gives_check(m)), m.uci()),
    )

    verified_wins: list[dict[str, Any]] = []
    refuted_forcing: list[dict[str, Any]] = []

    for m1 in forcing_moves:
        san1 = board.san(m1)
        tags: list[str] = []
        if board.gives_check(m1):
            tags.append("check")
        if board.is_capture(m1):
            tags.append("capture")
        if m1.promotion:
            tags.append("promotion")

        board.push(m1)

        # E1: forced mate in 1.
        if board.is_checkmate():
            board.pop()
            verified_wins.append(
                {
                    "move": m1.uci(),
                    "san": san1,
                    "tags": tags + ["mate_in_1"],
                    "swing": _MATE_SCORE,
                    "best_reply": "",
                }
            )
            continue

        # E1: forced mate in 2 across 100% of legal opponent replies.
        if _is_mate_in_2_forced(board):
            board.pop()
            verified_wins.append(
                {
                    "move": m1.uci(),
                    "san": san1,
                    "tags": tags + ["mate_in_2"],
                    "swing": _MATE_SCORE,
                    "best_reply": "all",
                }
            )
            continue

        # S2/S3: suppress material swings in promotion races and light queenless endgames.
        if suppress_material_swings:
            board.pop()
            continue

        # Full-reply minimax (checks ALL legal opponent replies m2, including opponent checkmate).
        worst_score = _MATE_SCORE
        worst_reply_san = ""
        for m2 in board.legal_moves:
            san2 = board.san(m2)
            board.push(m2)
            if board.is_checkmate():
                val = -_MATE_SCORE
            elif board.is_stalemate() or board.is_insufficient_material():
                val = 0.0
            else:
                val = _quiesce_material(
                    board, root_side, root_mat, quiesce_depth, -_MATE_SCORE, worst_score
                )
            board.pop()
            if val < worst_score:
                worst_score = val
                worst_reply_san = san2

        board.pop()
        swing = round(worst_score, 1)

        # E2: verified forcing win.
        if swing >= 1.5:
            verified_wins.append(
                {
                    "move": m1.uci(),
                    "san": san1,
                    "tags": tags + ["verified_win"],
                    "swing": swing,
                    "best_reply": worst_reply_san,
                }
            )
        # E3: refuted forcing trap (negative warning only).
        elif swing <= -2.0:
            refuted_forcing.append(
                {
                    "move": m1.uci(),
                    "san": san1,
                    "tags": tags + (["allows_mate"] if swing <= -50.0 else ["refuted"]),
                    "swing": swing,
                    "best_reply": worst_reply_san,
                }
            )

    verified_wins.sort(key=lambda n: (-n["swing"], n["move"]))
    refuted_forcing.sort(key=lambda n: (n["swing"], n["move"]))

    return {
        "root_side": "White" if root_side == chess.WHITE else "Black",
        "suppressed_material_swings": suppress_material_swings,
        "verified_wins": verified_wins[:max_branches],
        "refuted_forcing": refuted_forcing[:max_branches],
        # Backward-compatible flat view of sound verified wins only (no false positives).
        "nodes": verified_wins[:max_branches],
    }


def _load_motifs(patterns_path: Path | str) -> list[dict[str, Any]]:
    path = Path(patterns_path)
    key = str(path.resolve())
    if key in _MOTIFS_CACHE:
        return _MOTIFS_CACHE[key]
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    _MOTIFS_CACHE[key] = list(data)
    return _MOTIFS_CACHE[key]


def lookup_historical_motifs(
    phase: str,
    mg_patterns: dict[str, Any] | None = None,
    eg_patterns: dict[str, Any] | None = None,
    combo_graph: dict[str, Any] | None = None,
    patterns_path: Path | str = _DEFAULT_MOTIFS_PATH,
    max_motifs: int = 2,
) -> list[dict[str, str]]:
    """Match verified board/combination tags to at most 2 concise historical motifs."""
    active_tags: set[str] = set()
    if mg_patterns:
        if mg_patterns.get("hanging_opponent_pieces"):
            active_tags.add("hanging_opponent_pieces")
        if mg_patterns.get("our_hanging_pieces"):
            active_tags.add("our_hanging_pieces")
        if mg_patterns.get("pinned_pieces"):
            active_tags.add("pinned_pieces")
        if mg_patterns.get("fork_candidates"):
            active_tags.add("fork_candidates")
        if mg_patterns.get("back_rank_weakness"):
            active_tags.add("back_rank_weakness")
        if mg_patterns.get("has_heavy_pieces") and mg_patterns.get("open_files"):
            active_tags.add("open_files")
    if eg_patterns:
        if eg_patterns.get("passed_pawns"):
            active_tags.add("passed_pawns")
        if eg_patterns.get("direct_opposition"):
            active_tags.add("direct_opposition")
        if eg_patterns.get("rook_behind_passer"):
            active_tags.add("rook_behind_passer")
        if eg_patterns.get("opposite_bishops_endgame"):
            active_tags.add("opposite_bishops_endgame")
    if combo_graph:
        if combo_graph.get("verified_wins"):
            active_tags.add("wins_material")
        for node in combo_graph.get("verified_wins", []):
            active_tags.update(node.get("tags", []))

    scored: list[tuple[int, dict[str, Any]]] = []
    for motif in _load_motifs(patterns_path):
        if motif.get("phase") not in (phase, "any"):
            continue
        triggers = set(motif.get("triggers", []))
        overlap = len(active_tags & triggers)
        if overlap > 0:
            scored.append((overlap, motif))

    scored.sort(key=lambda pair: (-pair[0], pair[1].get("id", "")))
    return [
        {
            "id": str(m["id"]),
            "title": str(m["title"]),
            "ref": str(m.get("historical_ref", "")),
            "heuristic": str(m["heuristic"]),
        }
        for _, m in scored[:max_motifs]
    ]


def format_stage_context(
    fen: str,
    phase: str,
    branch_id: str,
    stage_cfg: dict[str, Any],
) -> str:
    """Format compact board/pattern/gated-tactics/historical context per stage config."""
    include_forcing = bool(stage_cfg.get("include_forcing", False))
    if stage_cfg.get("forcing_tactics_only"):
        include_forcing = branch_id in ("tactics_forcing", "anti_gambit_tactics")

    parts = [format_board_summary(fen, include_forcing=include_forcing)]

    mg_patterns: dict[str, Any] | None = None
    eg_patterns: dict[str, Any] | None = None
    combo_graph: dict[str, Any] | None = None

    if stage_cfg.get("use_middlegame_patterns") and phase == "middlegame":
        mg_patterns = detect_middlegame_patterns(fen)
        mg_lines: list[str] = []
        if mg_patterns["hanging_opponent_pieces"]:
            mg_lines.append(f"hanging_opp={','.join(mg_patterns['hanging_opponent_pieces'])}")
        if mg_patterns["our_hanging_pieces"]:
            mg_lines.append(f"hanging_ours={','.join(mg_patterns['our_hanging_pieces'])}")
        if mg_patterns["pinned_pieces"]:
            mg_lines.append(f"pins={','.join(mg_patterns['pinned_pieces'])}")
        if mg_patterns["fork_candidates"]:
            mg_lines.append(f"forks={' '.join(mg_patterns['fork_candidates'])}")
        if mg_patterns["back_rank_weakness"]:
            mg_lines.append("opp_back_rank_weak=true")
        if mg_patterns["has_heavy_pieces"] and mg_patterns["open_files"]:
            mg_lines.append(f"open_files={','.join(mg_patterns['open_files'])}")
        if mg_lines:
            parts.append("mg_patterns: " + " | ".join(mg_lines))

    if stage_cfg.get("use_endgame_patterns") and phase == "endgame":
        eg_patterns = detect_endgame_patterns(fen)
        passers = [
            f"{p['side']}:{p['square']}(steps={p['steps_to_queen']},in_sq={p['in_enemy_king_square']})"
            for p in eg_patterns["passed_pawns"]
        ]
        eg_lines = [
            f"king_dist={eg_patterns['king_distance']}",
            f"opposition={eg_patterns['direct_opposition']}",
            f"rook_behind_passer={eg_patterns['rook_behind_passer']}",
            f"ocb={eg_patterns['opposite_bishops_endgame']}",
        ]
        if passers:
            eg_lines.append(f"passers={','.join(passers)}")
        parts.append("eg_patterns: " + " | ".join(eg_lines))

    # S4: emit gated tactical facts only when verified wins or refuted traps are non-empty.
    graph_setting = stage_cfg.get("use_combo_graph", False)
    want_graph = graph_setting is True or graph_setting == "all" or (
        graph_setting == "tactics_only" and branch_id in ("tactics_forcing", "anti_gambit_tactics")
    )
    if want_graph:
        max_b = int(stage_cfg.get("combo_max_branches", 5))
        combo_graph = build_combination_graph(fen, max_branches=max_b)
        if combo_graph["verified_wins"]:
            vw_parts = []
            for n in combo_graph["verified_wins"]:
                swing_lbl = "mate" if n["swing"] >= 50 else f"{n['swing']:+.1f}"
                reply_lbl = f" vs {n['best_reply']}" if n["best_reply"] else ""
                vw_parts.append(f"{n['move']}({n['san']}:{swing_lbl}{reply_lbl})")
            parts.append(f"verified_tactics: {', '.join(vw_parts)}")
        if combo_graph["refuted_forcing"]:
            rf_parts = []
            for n in combo_graph["refuted_forcing"]:
                swing_lbl = "mate" if n["swing"] <= -50 else f"{n['swing']:+.1f}"
                rf_parts.append(f"{n['move']}({n['san']}->{n['best_reply']}:{swing_lbl})")
            parts.append(f"tactical_sacrifice_warning (verify deep mate/fork before rejecting): {', '.join(rf_parts)}")

    if stage_cfg.get("use_historical_motifs"):
        motifs = lookup_historical_motifs(phase, mg_patterns, eg_patterns, combo_graph)
        if motifs:
            m_lines = [f"  - {m['title']} ({m['ref']}): {m['heuristic']}" for m in motifs]
            parts.append("historical_motifs:\n" + "\n".join(m_lines))

    return "\n".join(parts)

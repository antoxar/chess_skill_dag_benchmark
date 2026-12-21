"""Competitive head-to-head chess arena: DAG v2 vs Flat vs AlphaBeta Engine."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from evals.pipeline_eval import load_eval_modes
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client
from src.trace import TraceWriter

_PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Classical PeSTO-style simplified piece-square bonus (from White's perspective, rank 1 -> 8).
_CENTER_BONUS = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 5, 5, 10, 10, 5, 5, 0],
    [0, 5, 15, 20, 20, 15, 5, 0],
    [5, 10, 20, 30, 30, 20, 10, 5],
    [5, 10, 20, 30, 30, 20, 10, 5],
    [0, 5, 15, 20, 20, 15, 5, 0],
    [0, 5, 5, 10, 10, 5, 5, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
]


def evaluate_board_cp(board: chess.Board) -> int:
    """Static evaluation in centipawns from the side-to-move's perspective."""
    if board.is_checkmate():
        return -100000
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0

    score = 0
    for sq, piece in board.piece_map().items():
        val = _PIECE_VALUES[piece.piece_type]
        r = chess.square_rank(sq)
        f = chess.square_file(sq)
        pos_bonus = _CENTER_BONUS[r][f] if piece.piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP) else 0
        if piece.color == chess.WHITE:
            score += val + pos_bonus
        else:
            score -= val + pos_bonus
    return score if board.turn == chess.WHITE else -score


class AlphaBetaEngine:
    """Deterministic pure-Python alpha-beta search engine opponent."""

    def __init__(self, depth: int = 2) -> None:
        self.depth = depth

    def _order_moves(self, board: chess.Board) -> list[chess.Move]:
        def _key(m: chess.Move) -> tuple[int, int, str]:
            cap = 1 if board.is_capture(m) else 0
            chk = 1 if board.gives_check(m) else 0
            return (-cap, -chk, m.uci())

        return sorted(board.legal_moves, key=_key)

    def _negamax(self, board: chess.Board, depth: int, alpha: int, beta: int) -> int:
        if board.is_checkmate():
            return -100000 - depth
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        if depth <= 0:
            return evaluate_board_cp(board)

        best = -200000
        for move in self._order_moves(board):
            board.push(move)
            val = -self._negamax(board, depth - 1, -beta, -alpha)
            board.pop()
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def select_move(self, board: chess.Board) -> tuple[chess.Move, int]:
        """Return (best_move, eval_cp_from_side_to_move)."""
        best_move = None
        best_val = -200000
        alpha = -200000
        beta = 200000
        for move in self._order_moves(board):
            board.push(move)
            val = -self._negamax(board, self.depth - 1, -beta, -alpha)
            board.pop()
            if val > best_val or best_move is None:
                best_val = val
                best_move = move
            if best_val > alpha:
                alpha = best_val
        assert best_move is not None
        return best_move, best_val


def run_match(
    white_player: str = "dag",
    black_player: str = "ab2",
    start_fen: str | None = None,
    max_plies: int = 40,
    mock: bool | None = None,
    traces_dir: str | Path = "traces",
) -> dict[str, Any]:
    """Play a full match between any pair of {dag, flat, ab2, ab3}."""
    board = chess.Board(start_fen) if start_fen else chess.Board()
    config = LLMConfig.from_env(mock_override=mock)
    modes = load_eval_modes("configs/eval_modes.json")

    dag_runner = DAGRunner(
        router=Router("skills", "data/opening_book.json"),
        client=build_llm_client(config),
        config=config,
        stage_configs=modes["balanced_dag"],
    )
    flat_runner = DAGRunner(
        router=Router("skills", "data/opening_book.json"),
        client=build_llm_client(config),
        config=config,
    )
    engines = {"ab2": AlphaBetaEngine(depth=2), "ab3": AlphaBetaEngine(depth=3)}
    oracle = AlphaBetaEngine(depth=2)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trace_path = Path(traces_dir) / f"match_{white_player}_vs_{black_player}_{run_id}.jsonl"
    move_history_san: list[str] = []
    handoffs = {chess.WHITE: None, chess.BLACK: None}
    stats = {
        "white": {"player": white_player, "tokens_in": 0, "fallbacks": 0, "moves": 0},
        "black": {"player": black_player, "tokens_in": 0, "fallbacks": 0, "moves": 0},
    }

    with TraceWriter(trace_path) as writer:
        for _ in range(max_plies):
            if board.is_game_over():
                break
            side_key = "white" if board.turn == chess.WHITE else "black"
            player = white_player if board.turn == chess.WHITE else black_player
            ply = board.ply()

            t0 = time.perf_counter()
            if player in engines:
                mv, cp = engines[player].select_move(board)
                rec = {
                    "ply": ply,
                    "side": side_key,
                    "player": player,
                    "selected_move": mv.uci(),
                    "eval_cp": cp,
                    "tokens_in_total": 0,
                    "evicted_on_transition": [],
                    "active_branches": [player],
                    "fallback_used": False,
                    "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            elif player == "dag":
                rec, handoffs[board.turn] = dag_runner.run_dag_step(
                    fen=board.fen(),
                    ply=ply,
                    move_history=move_history_san,
                    handoff_in=handoffs[board.turn],
                    position_id=f"ply_{ply}",
                )
                rec["side"] = side_key
                rec["player"] = player
            elif player == "flat":
                rec, handoffs[board.turn] = flat_runner.run_flat_step(
                    fen=board.fen(),
                    ply=ply,
                    handoff_in=handoffs[board.turn],
                    position_id=f"ply_{ply}",
                )
                rec["side"] = side_key
                rec["player"] = player
            else:
                raise ValueError(f"Unknown player: {player!r}")

            move_uci = rec["selected_move"]
            move_obj = chess.Move.from_uci(move_uci)
            san = board.san(move_obj)
            board.push(move_obj)
            move_history_san.append(san)

            # Evaluate resulting position with depth-2 oracle from White's perspective.
            _, post_cp = oracle.select_move(board) if not board.is_game_over() else (None, evaluate_board_cp(board))
            white_cp = post_cp if board.turn == chess.WHITE else -post_cp
            rec["san"] = san
            rec["post_white_cp"] = white_cp
            writer.write(rec)

            stats[side_key]["moves"] += 1
            stats[side_key]["tokens_in"] += int(rec.get("tokens_in_total", 0))
            if rec.get("fallback_used"):
                stats[side_key]["fallbacks"] += 1

    outcome = board.outcome()
    result_str = outcome.result() if outcome else "*"
    termination = outcome.termination.name if outcome else "MAX_PLIES"
    _, final_cp_side = oracle.select_move(board) if not board.is_game_over() else (None, evaluate_board_cp(board))
    final_white_cp = final_cp_side if board.turn == chess.WHITE else -final_cp_side

    return {
        "white": stats["white"],
        "black": stats["black"],
        "result": result_str,
        "termination": termination,
        "plies_played": len(move_history_san),
        "final_white_cp": final_white_cp,
        "pgn_moves": " ".join(move_history_san),
        "trace_path": str(trace_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play competitive chess match in arena.")
    parser.add_argument("--white", default="dag", help="dag | flat | ab2 | ab3")
    parser.add_argument("--black", default="ab2", help="dag | flat | ab2 | ab3")
    parser.add_argument("--start-fen", default=None)
    parser.add_argument("--max-plies", type=int, default=40)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)

    res = run_match(
        white_player=args.white,
        black_player=args.black,
        start_fen=args.start_fen,
        max_plies=args.max_plies,
        mock=True if args.mock else None,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Gauntlet against Stockfish UCI_LimitStrength (1320, 1500, 1800, 2000) with Elo + 95% CI."""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chess
import chess.engine

from evals.elo_ratings import GameRecord, fit_elo_with_ci
from evals.pipeline_eval import load_eval_modes
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client

OPENING_TABIYAS: list[tuple[str, list[str]]] = [
    ("open_italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]),
    ("ruy_lopez", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"]),
    ("sicilian_open", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"]),
    ("french_advance", ["e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5"]),
    ("closed_qgd", ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"]),
]


def _find_stockfish() -> str:
    found = shutil.which("stockfish")
    if found:
        return found
    local_bin = Path(".venv/bin/stockfish")
    if local_bin.exists():
        return str(local_bin)
    raise RuntimeError("stockfish binary not found")


def play_single_sf_game(
    sf_path: str,
    elo: int,
    dag_color: chess.Color,
    opening_name: str,
    opening_uci: list[str],
    mode: str,
    max_plies: int,
    mock: bool,
    player_type: str = "dag",
) -> dict[str, Any]:
    """Play one game between DAGRunner and Stockfish(UCI_LimitStrength=True, UCI_Elo=elo)."""
    modes = load_eval_modes("configs/eval_modes.json")
    cfg = LLMConfig.from_env(mock_override=True if mock else None)
    runner = DAGRunner(
        router=Router("skills", "data/opening_book.json"),
        client=build_llm_client(cfg),
        config=cfg,
        stage_configs=modes[mode],
    )

    board = chess.Board()
    san_hist: list[str] = []
    for uci in opening_uci:
        mv = chess.Move.from_uci(uci)
        san_hist.append(board.san(mv))
        board.push(mv)

    handoff = None
    tokens_in = 0
    fallbacks = 0
    dag_moves = 0

    with chess.engine.SimpleEngine.popen_uci(sf_path) as engine:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        for _ in range(max_plies):
            if board.is_game_over():
                break
            if board.turn == dag_color:
                if player_type == "flat":
                    rec, handoff = runner.run_flat_step(
                        fen=board.fen(),
                        ply=board.ply(),
                        handoff_in=handoff,
                        position_id=f"sf{elo}_{opening_name}_p{board.ply()}",
                    )
                else:
                    rec, handoff = runner.run_dag_step(
                        fen=board.fen(),
                        ply=board.ply(),
                        move_history=san_hist,
                        handoff_in=handoff,
                        position_id=f"sf{elo}_{opening_name}_p{board.ply()}",
                    )
                mv = chess.Move.from_uci(rec["selected_move"])
                tokens_in += int(rec.get("tokens_in_total", 0))
                if rec.get("fallback_used"):
                    fallbacks += 1
                dag_moves += 1
            else:
                res = engine.play(board, chess.engine.Limit(time=0.05))
                assert res.move is not None
                mv = res.move
            san_hist.append(board.san(mv))
            board.push(mv)

        outcome = board.outcome()
        if outcome is not None:
            if outcome.winner is None:
                score = 0.5
            elif outcome.winner == dag_color:
                score = 1.0
            else:
                score = 0.0
            term = outcome.termination.name
        else:
            # Adjudicate unfinished game at max_plies using full-strength Stockfish depth-10 eval.
            engine.configure({"UCI_LimitStrength": False})
            info = engine.analyse(board, chess.engine.Limit(depth=10))
            cp = info["score"].pov(dag_color).score(mate_score=10000) or 0
            if cp >= 250:
                score = 1.0
                term = f"ADJ_WIN({cp}cp)"
            elif cp <= -250:
                score = 0.0
                term = f"ADJ_LOSS({cp}cp)"
            else:
                score = 0.5
                term = f"ADJ_DRAW({cp}cp)"

    return {
        "elo": elo,
        "opening": opening_name,
        "dag_color": "W" if dag_color == chess.WHITE else "B",
        "score": score,
        "termination": term,
        "plies": len(san_hist),
        "tokens_in": tokens_in,
        "fallbacks": fallbacks,
        "dag_moves": dag_moves,
    }


def run_gauntlet(
    elos: list[int],
    mode: str = "balanced_dag",
    max_plies: int = 70,
    mock: bool = False,
    player_type: str = "dag",
) -> dict[str, Any]:
    sf_path = _find_stockfish()
    tasks: list[tuple[int, chess.Color, str, list[str]]] = []
    for elo in elos:
        for name, uci_list in OPENING_TABIYAS:
            tasks.append((elo, chess.WHITE, name, uci_list))
            tasks.append((elo, chess.BLACK, name, uci_list))

    def _worker(t: tuple[int, chess.Color, str, list[str]]) -> dict[str, Any]:
        elo, col, name, uci_list = t
        return play_single_sf_game(sf_path, elo, col, name, uci_list, mode, max_plies, mock, player_type=player_type)

    with ThreadPoolExecutor(max_workers=min(2, len(tasks))) as pool:
        results = list(pool.map(_worker, tasks))

    by_elo: dict[int, list[dict[str, Any]]] = {e: [] for e in elos}
    records: list[GameRecord] = []
    anchors: dict[str, float] = {f"SF_{e}": float(e) for e in elos}
    player_label = "FLAT_Player" if player_type == "flat" else "DAG_Player"
    for r in results:
        by_elo[r["elo"]].append(r)
        sf_id = f"SF_{r['elo']}"
        if r["dag_color"] == "W":
            records.append(GameRecord(player_label, sf_id, r["score"]))
        else:
            records.append(GameRecord(sf_id, player_label, 1.0 - r["score"]))

    summary = []
    for e in elos:
        gs = by_elo[e]
        pts = sum(g["score"] for g in gs)
        wins = sum(1 for g in gs if g["score"] == 1.0)
        draws = sum(1 for g in gs if g["score"] == 0.5)
        losses = sum(1 for g in gs if g["score"] == 0.0)
        tok = sum(g["tokens_in"] for g in gs)
        fb = sum(g["fallbacks"] for g in gs)
        summary.append({
            "sf_elo": e,
            "games": len(gs),
            "wdl": f"{wins}-{draws}-{losses}",
            "score_pct": round(100.0 * pts / len(gs), 1),
            "tokens_in": tok,
            "fallbacks": fb,
        })

    ratings = fit_elo_with_ci(records, anchors=anchors, bootstrap_n=1000)
    dag_rating = next(r for r in ratings if r["player"] == player_label)
    return {"summary": summary, "dag_elo": dag_rating, "games": results}


def main() -> int:
    p = argparse.ArgumentParser(description="Run Stockfish UCI_LimitStrength gauntlet.")
    p.add_argument("--elos", default="1320,1500,1800,2000")
    p.add_argument("--mode", default="balanced_dag")
    p.add_argument("--player", default="dag", choices=["dag", "flat"])
    p.add_argument("--max-plies", type=int, default=70)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()

    elos = [int(x.strip()) for x in args.elos.split(",") if x.strip()]
    out = run_gauntlet(elos=elos, mode=args.mode, max_plies=args.max_plies, mock=args.mock, player_type=args.player)
    print(json.dumps({"player": args.player, "summary": out["summary"], "rating": out["dag_elo"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

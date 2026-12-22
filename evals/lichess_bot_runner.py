"""Lichess Bot API runner for playing live rated/casual games with DAGRunner."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from typing import Any

import chess
from dotenv import load_dotenv

from evals.pipeline_eval import load_eval_modes
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client

LICHESS_API = "https://lichess.org/api"


def _api_post(path: str, token: str, data: bytes = b"") -> dict[str, Any]:
    req = urllib.request.Request(
        f"{LICHESS_API}{path}",
        data=data,
        method="POST",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = resp.read().decode("utf-8").strip()
        return json.loads(body) if body else {}


def _stream_ndjson(path: str, token: str) -> Any:
    req = urllib.request.Request(
        f"{LICHESS_API}{path}",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/x-ndjson"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if line:
                yield json.loads(line)


def play_lichess_game(game_id: str, token: str, mode: str = "balanced_dag", mock: bool = False) -> None:
    """Stream a single Lichess bot game and play moves using DAGRunner."""
    modes = load_eval_modes("configs/eval_modes.json")
    cfg = LLMConfig.from_env(mock_override=True if mock else None)
    runner = DAGRunner(
        router=Router("skills", "data/opening_book.json"),
        client=build_llm_client(cfg),
        config=cfg,
        stage_configs=modes[mode],
    )
    handoff = None
    bot_color: chess.Color | None = None

    for event in _stream_ndjson(f"/bot/game/stream/{game_id}", token):
        etype = event.get("type")
        if etype == "gameFull":
            white_id = str(event.get("white", {}).get("id", "")).lower()
            black_id = str(event.get("black", {}).get("id", "")).lower()
            bot_id = os.getenv("LICHESS_BOT_ID", "").strip().lower()
            if not bot_id:
                raise RuntimeError("LICHESS_BOT_ID must be set in environment to identify bot color.")
            if bot_id == white_id:
                bot_color = chess.WHITE
            elif bot_id == black_id:
                bot_color = chess.BLACK
            else:
                raise RuntimeError(f"LICHESS_BOT_ID={bot_id!r} not in gameFull white={white_id!r}, black={black_id!r}")
            state = event.get("state", {})
        elif etype == "gameState":
            state = event
        else:
            continue

        if state.get("status") not in ("created", "started"):
            break
        moves_str = state.get("moves", "").strip()
        uci_moves = moves_str.split() if moves_str else []
        board = chess.Board()
        san_hist: list[str] = []
        for uci in uci_moves:
            mv = chess.Move.from_uci(uci)
            san_hist.append(board.san(mv))
            board.push(mv)

        if board.is_game_over() or board.turn != bot_color:
            continue

        rec, handoff = runner.run_dag_step(
            fen=board.fen(),
            ply=board.ply(),
            move_history=san_hist,
            handoff_in=handoff,
            position_id=f"{game_id}_ply_{board.ply()}",
        )
        _api_post(f"/bot/game/{game_id}/move/{rec['selected_move']}", token)


def run_bot_loop(token: str, mode: str = "balanced_dag", max_games: int = 5) -> None:
    """Listen on Lichess /stream/event, accept challenges, and play games."""
    games_played = 0
    for ev in _stream_ndjson("/stream/event", token):
        etype = ev.get("type")
        if etype == "challenge":
            cid = ev["challenge"]["id"]
            if ev["challenge"].get("variant", {}).get("key") == "standard":
                _api_post(f"/challenge/{cid}/accept", token)
            else:
                _api_post(f"/challenge/{cid}/decline", token)
        elif etype == "gameStart":
            gid = ev["game"]["id"]
            play_lichess_game(gid, token, mode=mode)
            games_played += 1
            if games_played >= max_games:
                break


def main() -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="Lichess Bot API runner backed by DAGRunner.")
    p.add_argument("--mode", default="balanced_dag", choices=["economy_fast", "balanced_dag", "deep_tactical_graph"])
    p.add_argument("--max-games", type=int, default=5)
    args = p.parse_args()

    token = os.getenv("LICHESS_BOT_TOKEN", "").strip()
    if not token:
        print("LICHESS_BOT_TOKEN not set. Export LICHESS_BOT_TOKEN and LICHESS_BOT_ID to connect to Lichess Bot API.")
        return 0
    run_bot_loop(token, mode=args.mode, max_games=args.max_games)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

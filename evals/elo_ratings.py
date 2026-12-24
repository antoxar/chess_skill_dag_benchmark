"""Ordo / BayesElo-style Bradley-Terry MLE Elo and bootstrap 95% CI over anchor games."""

from __future__ import annotations

import argparse
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.engine


@dataclass(frozen=True)
class GameRecord:
    """Single match outcome from White's perspective (1.0=W win, 0.5=draw, 0.0=B win)."""

    white: str
    black: str
    score_white: float


class StockfishAnchor:
    """Optional Stockfish UCI_LimitStrength / UCI_Elo opponent when binary is installed."""

    def __init__(self, uci_elo: int = 1350, time_limit_s: float = 0.05) -> None:
        self.path = shutil.which("stockfish") or (".venv/bin/stockfish" if Path(".venv/bin/stockfish").exists() else None)
        self.uci_elo = uci_elo
        self.time_limit_s = time_limit_s
        self._engine: chess.engine.SimpleEngine | None = None

    @property
    def available(self) -> bool:
        return self.path is not None

    def __enter__(self) -> StockfishAnchor:
        if self.path is None:
            raise RuntimeError("stockfish binary not found on PATH")
        self._engine = chess.engine.SimpleEngine.popen_uci(self.path)
        self._engine.configure({"UCI_LimitStrength": True, "UCI_Elo": self.uci_elo})
        return self

    def __exit__(self, *_: Any) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    def select_move(self, board: chess.Board) -> chess.Move:
        assert self._engine is not None
        res = self._engine.play(board, chess.engine.Limit(time=self.time_limit_s))
        assert res.move is not None
        return res.move


def _expected_score(r_a: float, r_b: float) -> float:
    diff = max(-1200.0, min(1200.0, r_b - r_a))
    return 1.0 / (1.0 + math.pow(10.0, diff / 400.0))


def _fit_mle(
    players: list[str],
    games: list[GameRecord],
    anchors: dict[str, float],
    iters: int = 400,
    lr: float = 40.0,
) -> dict[str, float]:
    """Fit Bradley-Terry logistic MLE ratings keeping anchor ratings fixed."""
    ratings = {p: anchors.get(p, 1200.0) for p in players}
    for _ in range(iters):
        grad = {p: 0.0 for p in players}
        for g in games:
            exp_w = _expected_score(ratings[g.white], ratings[g.black])
            err = g.score_white - exp_w
            grad[g.white] += err
            grad[g.black] -= err
        # Small L2 prior toward 1200 keeps undefeated/zero-loss players finite.
        for p in players:
            if p in anchors:
                continue
            prior = -0.01 * (ratings[p] - 1200.0) / 400.0
            ratings[p] += lr * (grad[p] + prior)
    return ratings


def fit_elo_with_ci(
    games: list[GameRecord],
    anchors: dict[str, float],
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute MLE Elo and 95% bootstrap confidence intervals for every player."""
    players = sorted({g.white for g in games} | {g.black for g in games})
    point = _fit_mle(players, games, anchors)

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {p: [] for p in players}
    n_games = len(games)
    for _ in range(bootstrap_n):
        boot = [games[rng.randrange(n_games)] for _ in range(n_games)]
        est = _fit_mle(players, boot, anchors, iters=400, lr=40.0)
        for p in players:
            samples[p].append(est[p])

    rows: list[dict[str, Any]] = []
    for p in players:
        played = [g for g in games if g.white == p or g.black == p]
        pts = sum(g.score_white if g.white == p else (1.0 - g.score_white) for g in played)
        s_sorted = sorted(samples[p])
        lo = s_sorted[int(0.025 * len(s_sorted))]
        hi = s_sorted[min(len(s_sorted) - 1, int(0.975 * len(s_sorted)))]
        rows.append({
            "player": p,
            "elo": round(point[p], 1),
            "ci95_low": round(lo, 1),
            "ci95_high": round(hi, 1),
            "games": len(played),
            "score_pct": round(100.0 * pts / max(1, len(played)), 1),
            "is_anchor": p in anchors,
        })
    rows.sort(key=lambda r: r["elo"], reverse=True)
    return rows


# Observed match outcomes from our session's arena & H2H series (1.0=win, 0.5=draw, 0.0=loss).
OBSERVED_MATCHES: list[GameRecord] = [
    # vs AB2 (anchor 1100) & AB3 (anchor 1300)
    GameRecord("Gemini_3Flash_DAG", "ab3", 0.5),
    GameRecord("Gemini_31Pro_DAG", "ab3", 1.0),
    GameRecord("Gemini_Hyd_DAG", "ab2", 1.0),
    GameRecord("Gemini_Hyd_FLAT", "ab2", 1.0),
    GameRecord("Gemini_Hyd_brumar", "ab2", 1.0),
    GameRecord("Gemini_Hyd_llm_chess", "ab2", 1.0),
    GameRecord("Qwen25_72B_DAG", "ab2", 0.0),
    GameRecord("Qwen25_72B_FLAT", "ab2", 0.0),
    # Direct H2H games (full mate-to-mate & bilateral)
    GameRecord("Gemini_3Flash_DAG", "Gemini_31Pro_FLAT", 1.0),
    GameRecord("Gemini_Hyd_DAG", "Gemini_Hyd_FLAT", 1.0),
    GameRecord("Gemini_Hyd_DAG", "Gemini_Hyd_llm_chess", 1.0),
    GameRecord("Gemini_Hyd_FLAT", "Gemini_Hyd_DAG", 0.5),
    GameRecord("Gemini_Hyd_llm_chess", "Gemini_Hyd_DAG", 0.5),
    GameRecord("Gemini_Hyd_DAG", "Gemini_Hyd_brumar", 0.5),
]


def main() -> int:
    p = argparse.ArgumentParser(description="Compute Ordo/BayesElo-style relative Elo + 95% CI.")
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()

    anchors = {"ab2": 1100.0, "ab3": 1300.0}
    rows = fit_elo_with_ci(OBSERVED_MATCHES, anchors=anchors, bootstrap_n=args.bootstrap)
    print(f"Stockfish on PATH: {bool(shutil.which('stockfish'))} | Anchors: ab2=1100, ab3=1300 | Bootstrap={args.bootstrap}")
    for r in rows:
        tag = " [ANCHOR]" if r["is_anchor"] else ""
        print(
            f"- {r['player']:22s} | Elo={r['elo']:6.1f} (95% CI: {r['ci95_low']:6.1f}..{r['ci95_high']:6.1f}) "
            f"| G={r['games']} | Score={r['score_pct']:5.1f}%{tag}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

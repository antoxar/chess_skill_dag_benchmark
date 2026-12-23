"""Fetch diverse, stratified real Lichess puzzles via the HuggingFace Datasets REST API."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import chess

from src.features import extract_features

HF_PUZZLES_BASE = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=Lichess%2Fchess-puzzles&config=default&split=train"
)


def _rating_band(rating: int) -> str:
    if rating < 1600:
        return "1200-1599"
    if rating < 2000:
        return "1600-1999"
    return "2000-2500"


def _bucket_for(fen: str, ply: int) -> str:
    f = extract_features(fen, ply=ply)
    if ply <= 14 and not f.both_castled and f.queens_count == 2 and f.piece_count >= 24:
        return "opening"
    if f.opposite_colored_bishops:
        return "opposite_bishops"
    if f.piece_count <= 10 or (f.queens_count == 0 and f.non_pawn_king_count <= 4):
        return "endgame_pawn_light"
    if f.queens_count == 0:
        return "endgame_rook_minor"
    if f.queens_count == 1:
        return "single_queen"
    return "middlegame_2q"


def _fetch_page(offset: int, length: int = 100, retries: int = 3) -> list[dict[str, Any]]:
    url = f"{HF_PUZZLES_BASE}&offset={offset}&length={length}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "chess-skill-dag-benchmark/0.1"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return list(json.load(resp).get("rows", []))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if attempt + 1 >= retries:
                raise RuntimeError(f"Failed fetching offset={offset}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    return []


def fetch_and_save_puzzles(
    output_path: str | Path = "data/lichess_100_puzzles.json",
    target_count: int = 100,
    min_rating: int = 1200,
    max_rating: int = 2500,
    exclude_mate1: bool = False,
    max_pages: int = 15,
) -> list[dict[str, Any]]:
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    page_size = 100

    for page in range(max_pages):
        offset = page * page_size
        rows = _fetch_page(offset=offset, length=page_size)
        if not rows:
            break
        for entry in rows:
            row = entry.get("row", {})
            pid = str(row.get("PuzzleId", "")).strip()
            if not pid or pid in seen_ids:
                continue
            rating = int(row.get("Rating", 0))
            if not (min_rating <= rating <= max_rating):
                continue
            themes = list(row.get("Themes") or [])
            if exclude_mate1 and ("mateIn1" in themes or "oneMove" in themes):
                continue
            moves = str(row.get("Moves", "")).split()
            if len(moves) < 2:
                continue
            if exclude_mate1 and len(moves) < 4:
                continue
            raw_fen = str(row.get("FEN", ""))
            try:
                board = chess.Board(raw_fen)
                setup_move = chess.Move.from_uci(moves[0])
                if setup_move not in board.legal_moves:
                    continue
                board.push(setup_move)
                gt_move = chess.Move.from_uci(moves[1])
                if gt_move not in board.legal_moves:
                    continue
            except ValueError:
                continue

            seen_ids.add(pid)
            fen = board.fen()
            ply = board.ply()
            bucket = _bucket_for(fen, ply)
            band = _rating_band(rating)
            item = {
                "id": f"lichess_{pid}",
                "puzzle_id": pid,
                "ply": ply,
                "fen": fen,
                "rating": rating,
                "rating_band": band,
                "themes": themes,
                "bucket": bucket,
                "reset_router": True,
                "ground_truth_best_uci": gt_move.uci(),
                "ground_truth_best_san": board.san(gt_move),
            }
            strata.setdefault((bucket, band), []).append(item)

        total_available = sum(len(v) for v in strata.values())
        # Stop early once we have healthy headroom across strata.
        if total_available >= target_count * 2 and page >= 4:
            break

    # Deterministic round-robin across (bucket, rating_band) for balanced coverage.
    bucket_order = [
        "opening",
        "middlegame_2q",
        "single_queen",
        "opposite_bishops",
        "endgame_rook_minor",
        "endgame_pawn_light",
    ]
    band_order = ["1200-1599", "1600-1999", "2000-2500"]
    ordered_keys = [
        (b, r) for b in bucket_order for r in band_order if (b, r) in strata
    ] + [k for k in sorted(strata) if k not in {(b, r) for b in bucket_order for r in band_order}]

    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < target_count:
        added_any = False
        for key in ordered_keys:
            items = strata[key]
            if idx < len(items):
                selected.append(items[idx])
                added_any = True
                if len(selected) >= target_count:
                    break
        if not added_any:
            break
        idx += 1

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch stratified Lichess puzzles from HuggingFace.")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", default="data/lichess_100_puzzles.json")
    parser.add_argument("--min-rating", type=int, default=1200)
    parser.add_argument("--max-rating", type=int, default=2500)
    parser.add_argument("--exclude-mate1", action="store_true")
    parser.add_argument("--max-pages", type=int, default=15)
    args = parser.parse_args(argv)

    puzzles = fetch_and_save_puzzles(
        output_path=args.output,
        target_count=args.count,
        min_rating=args.min_rating,
        max_rating=args.max_rating,
        exclude_mate1=args.exclude_mate1,
        max_pages=args.max_pages,
    )
    print(f"Saved {len(puzzles)} unique puzzles to {args.output}")
    by_bucket: dict[str, int] = {}
    by_band: dict[str, int] = {}
    for p in puzzles:
        by_bucket[p["bucket"]] = by_bucket.get(p["bucket"], 0) + 1
        by_band[p["rating_band"]] = by_band.get(p["rating_band"], 0) + 1
    print("By bucket:", dict(sorted(by_bucket.items())))
    print("By rating:", dict(sorted(by_band.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

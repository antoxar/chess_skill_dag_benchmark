---
name: tactics_forcing
description: Forcing-move safety net scanning checks, captures, pins, and double attacks.
triggers:
  - always_active_safety_net
  - in_check == true
---

## Forcing Tactics Checklist
- When in check, enumerate every legal evasion: king move, safe capture, or interposition.
- Evaluate checks and captures strictly by the opponent's best reply: reject spite/empty checks that help the enemy king advance or lose a passed pawn, and reject captures that lose material after recapture without forced mate or a winning fork.
- List all legal captures in decreasing material value and inspect recaptures deeply.
- Detect undefended enemy pieces and loose pawns vulnerable to immediate double attacks.
- Check absolute and relative pins along ranks, files, and diagonals before moving pieces.
- Look for skewers, discovered checks, and overloaded defenders guarding two targets.
- Inspect back-rank weaknesses and confirm whether luft is urgently required this turn.
- Count attackers versus defenders accurately on every contested tactical square.
- Verify the opponent's strongest forcing reply (check or capture) to your candidate move.
- Reject flashy tactical sacrifices unless every critical defensive response is refuted.
- Confirm pawn promotions, en passant captures, and Zwischenzug options are not missed.
- Shortlist top 2 forcing candidates, simulate opponent's sharpest reply to each, and rerank before final choice.

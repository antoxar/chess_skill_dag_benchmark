---
name: opposite_bishops
description: Opposite-colored bishop heuristics for blockades, fortresses, and trade discipline.
triggers:
  - opposite_colored_bishops == true
  - event == opposite_bishops_detected
---

## Opposite-Colored Bishops Checklist
- Attackers should keep heavy pieces on the board because bishops alone draw easily.
- Defenders should trade rooks aggressively toward a pure drawish opposite-bishop finish.
- Establish an iron blockade on the square color matching your own defending bishop.
- Place your pawns on squares controlled by your bishop rather than leaving them color-bound.
- Create two widely separated passed pawns to stretch the enemy bishop beyond defense.
- Avoid empty pawn swaps that shrink the board and make a fortress trivial to construct.
- Combine your bishop with a rook or queen to pile pressure on weak squares of your color.
- Watch out for color-complex king attacks when the defender lacks that diagonal's bishop.
- Keep your king tucked beside the blockade point if defending down one or two pawns.
- Use king marches toward enemy weak pawns while the bishops neutralize one another.
- Reject premature simplification into a pure bishop ending unless calculation proves a win.

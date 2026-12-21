"""Immutable JSONL trace logging and divergence comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class TraceWriter:
    """Append-only JSONL trace writer persisting one record per ply."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=False)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def load_trace(path: str | Path) -> list[dict[str, Any]]:
    """Load all JSONL trace records from disk."""
    trace_path = Path(path)
    records: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _compare_pair(rec_a: dict[str, Any], rec_b: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    if rec_a.get("active_branches") != rec_b.get("active_branches"):
        fields.append("active_branches")
    summary_a = (rec_a.get("handoff_out") or {}).get("summary")
    summary_b = (rec_b.get("handoff_out") or {}).get("summary")
    if summary_a != summary_b:
        fields.append("handoff_out.summary")
    if rec_a.get("selected_move") != rec_b.get("selected_move"):
        fields.append("selected_move")
    return fields


def find_all_divergences(
    trace_a: list[dict[str, Any]],
    trace_b: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return all plies where active_branches, handoff_out.summary, or selected_move differ."""
    divergences: list[dict[str, Any]] = []
    shared_len = min(len(trace_a), len(trace_b))
    for idx in range(shared_len):
        rec_a = trace_a[idx]
        rec_b = trace_b[idx]
        fields = _compare_pair(rec_a, rec_b)
        if fields:
            divergences.append(
                {
                    "ply": rec_a.get("ply", idx),
                    "position_id": rec_a.get("position_id", ""),
                    "fields": fields,
                    "a": {
                        "active_branches": rec_a.get("active_branches"),
                        "handoff_out_summary": (rec_a.get("handoff_out") or {}).get("summary"),
                        "selected_move": rec_a.get("selected_move"),
                    },
                    "b": {
                        "active_branches": rec_b.get("active_branches"),
                        "handoff_out_summary": (rec_b.get("handoff_out") or {}).get("summary"),
                        "selected_move": rec_b.get("selected_move"),
                    },
                }
            )
    if len(trace_a) != len(trace_b):
        extra = trace_a[shared_len] if len(trace_a) > shared_len else trace_b[shared_len]
        divergences.append(
            {
                "ply": extra.get("ply", shared_len),
                "position_id": extra.get("position_id", ""),
                "fields": ["length_mismatch"],
                "a": {"length": len(trace_a)},
                "b": {"length": len(trace_b)},
            }
        )
    return divergences


def find_first_divergence(
    trace_a: list[dict[str, Any]],
    trace_b: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the first ply where trace_a and trace_b diverge, or None if aligned."""
    divergences = find_all_divergences(trace_a, trace_b)
    return divergences[0] if divergences else None

"""Evaluation metrics separating router errors from skill execution failures."""

from __future__ import annotations

import math
from typing import Any


def _safe_rate(numerator: int | float, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(float(numerator) / float(denominator), 4)


def _safe_avg(values: list[int | float]) -> float:
    if not values:
        return 0.0
    return round(float(sum(values)) / float(len(values)), 2)


def _rating_band(rating: int) -> str:
    if rating < 1800:
        return "<1800"
    if rating < 2200:
        return "1800-2199"
    return "2200+"


def compute_metrics(
    trace: list[dict[str, Any]],
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute core efficiency, reliability, and router-vs-skill attribution metrics."""
    n = len(trace)
    if n == 0:
        return {
            "count": 0,
            "mode": "unknown",
            "puzzle_accuracy": None,
            "puzzle_correct": 0,
            "puzzle_total": 0,
            "accuracy_by_bucket": {},
            "accuracy_by_rating_band": {},
            "tokens_per_correct_solve": None,
            "legal_first_try_rate": 0.0,
            "fallback_rate": 0.0,
            "avg_tokens_in_total": 0.0,
            "avg_tokens_out_total": 0.0,
            "total_tokens_in": 0,
            "total_tokens_out": 0,
            "peak_tokens_in_branch": 0,
            "avg_wall_clock_ms": 0.0,
            "escalation_rate": 0.0,
            "book_hit_rate": 0.0,
            "router_error_rate": None,
            "skill_failure_rate": 0.0,
        }

    mode = str(trace[0].get("mode", "unknown"))
    pos_by_id = {str(p.get("id", "")): p for p in positions if p.get("id")}
    pos_by_ply = {int(p["ply"]): p for p in positions if "ply" in p}

    legal_first_try = sum(1 for r in trace if r.get("legal_on_first_try"))
    fallbacks = sum(1 for r in trace if r.get("fallback_used"))
    tokens_in_totals = [int(r.get("tokens_in_total", 0)) for r in trace]
    tokens_out_totals = [int(r.get("tokens_out_total", 0)) for r in trace]
    peak_tokens = max((int(r.get("peak_tokens_in_branch", 0)) for r in trace), default=0)
    wall_ms = [float(r.get("wall_clock_ms", 0.0)) for r in trace]
    escalations = sum(1 for r in trace if r.get("escalation_triggered"))
    book_hits = sum(1 for r in trace if r.get("source") == "opening_book")

    gt_total = 0
    gt_correct = 0
    bucket_counts: dict[str, list[int]] = {}
    band_counts: dict[str, list[int]] = {}
    for rec in trace:
        pos = pos_by_id.get(str(rec.get("position_id", ""))) or pos_by_ply.get(
            int(rec.get("ply", -1))
        )
        if pos and pos.get("ground_truth_best_uci"):
            is_ok = (
                1
                if (not rec.get("fallback_used") and rec.get("selected_move") == pos["ground_truth_best_uci"])
                else 0
            )
            gt_total += 1
            gt_correct += is_ok
            if pos.get("bucket"):
                bk = str(pos["bucket"])
                bucket_counts.setdefault(bk, [0, 0])
                bucket_counts[bk][0] += is_ok
                bucket_counts[bk][1] += 1
            if pos.get("rating") is not None:
                band = _rating_band(int(pos["rating"]))
                band_counts.setdefault(band, [0, 0])
                band_counts[band][0] += is_ok
                band_counts[band][1] += 1

    puzzle_accuracy = _safe_rate(gt_correct, gt_total) if gt_total > 0 else None
    accuracy_by_bucket = {
        bk: {"correct": ok, "total": tot, "rate": _safe_rate(ok, tot)}
        for bk, (ok, tot) in sorted(bucket_counts.items())
    }
    accuracy_by_rating_band = {
        band: {"correct": ok, "total": tot, "rate": _safe_rate(ok, tot)}
        for band, (ok, tot) in sorted(band_counts.items())
    }
    total_tokens_in = sum(tokens_in_totals)
    total_tokens_out = sum(tokens_out_totals)
    tokens_per_correct_solve = (
        round(float(total_tokens_in) / float(gt_correct), 1) if gt_correct > 0 else None
    )

    router_error_rate: float | None = None
    correctly_routed: list[dict[str, Any]] = []

    if mode == "dag":
        router_errors = 0
        labeled_count = 0
        for rec in trace:
            pos = pos_by_id.get(str(rec.get("position_id", ""))) or pos_by_ply.get(
                int(rec.get("ply", -1))
            )
            if pos is None:
                continue
            has_label = "expected_events" in pos or "expected_branches" in pos
            if not has_label:
                correctly_routed.append(rec)
                continue
            labeled_count += 1
            events_ok = True
            branches_ok = True
            if "expected_events" in pos:
                events_ok = list(rec.get("events", [])) == list(pos["expected_events"])
            if "expected_branches" in pos:
                branches_ok = list(rec.get("active_branches", [])) == list(pos["expected_branches"])
            if events_ok and branches_ok:
                correctly_routed.append(rec)
            else:
                router_errors += 1
        router_error_rate = _safe_rate(router_errors, labeled_count)
    else:
        correctly_routed = list(trace)

    skill_failures = sum(
        1 for r in correctly_routed if r.get("fallback_used") or not r.get("legal_on_first_try")
    )
    skill_failure_rate = _safe_rate(skill_failures, len(correctly_routed))

    return {
        "count": n,
        "mode": mode,
        "puzzle_accuracy": puzzle_accuracy,
        "puzzle_correct": gt_correct,
        "puzzle_total": gt_total,
        "accuracy_by_bucket": accuracy_by_bucket,
        "accuracy_by_rating_band": accuracy_by_rating_band,
        "tokens_per_correct_solve": tokens_per_correct_solve,
        "legal_first_try_rate": _safe_rate(legal_first_try, n),
        "fallback_rate": _safe_rate(fallbacks, n),
        "avg_tokens_in_total": _safe_avg(tokens_in_totals),
        "avg_tokens_out_total": _safe_avg(tokens_out_totals),
        "total_tokens_in": total_tokens_in,
        "total_tokens_out": total_tokens_out,
        "peak_tokens_in_branch": peak_tokens,
        "avg_wall_clock_ms": _safe_avg(wall_ms),
        "escalation_rate": _safe_rate(escalations, n),
        "book_hit_rate": _safe_rate(book_hits, n),
        "router_error_rate": router_error_rate,
        "skill_failure_rate": skill_failure_rate,
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return exact 95% Wilson score confidence interval ``(low, high)`` in [0.0, 1.0]."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def paired_mcnemar(
    trace_a: list[dict[str, Any]],
    trace_b: list[dict[str, Any]],
    gt_by_id: dict[str, str],
) -> dict[str, Any]:
    """Compute paired McNemar test between two traces over matching ``position_id``s."""
    map_a = {
        str(r.get("position_id", "")): (
            str(r.get("selected_move", "")).strip().lower(),
            bool(r.get("fallback_used")),
        )
        for r in trace_a
    }
    map_b = {
        str(r.get("position_id", "")): (
            str(r.get("selected_move", "")).strip().lower(),
            bool(r.get("fallback_used")),
        )
        for r in trace_b
    }
    shared = [pid for pid in gt_by_id if pid in map_a and pid in map_b]

    both_ok = both_bad = a_only = b_only = 0
    for pid in shared:
        gt = str(gt_by_id[pid]).strip().lower()
        mv_a, fb_a = map_a[pid]
        mv_b, fb_b = map_b[pid]
        ok_a = (not fb_a) and (mv_a == gt)
        ok_b = (not fb_b) and (mv_b == gt)
        if ok_a and ok_b:
            both_ok += 1
        elif ok_a and not ok_b:
            a_only += 1
        elif not ok_a and ok_b:
            b_only += 1
        else:
            both_bad += 1

    discordant = a_only + b_only
    if discordant == 0:
        p_val = 1.0
    else:
        # Exact two-sided binomial p-value for McNemar discordant pairs
        k_min = min(a_only, b_only)
        p_val = min(
            1.0,
            2.0 * sum(math.comb(discordant, k) for k in range(k_min + 1)) * (0.5**discordant),
        )
    return {
        "n_paired": len(shared),
        "both_correct": both_ok,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_wrong": both_bad,
        "p_value": round(p_val, 6),
    }


def classify_failure_types(
    trace: list[dict[str, Any]],
    gt_by_id: dict[str, str],
    *,
    cp_losses: dict[str, float] | None = None,
    blunder_cp_threshold: float = 150.0,
) -> dict[str, int]:
    """Split failures into format/illegal, legal blunder, and wrong-but-reasonable."""
    counts = {
        "correct": 0,
        "illegal_or_format_failure": 0,
        "legal_blunder": 0,
        "wrong_but_reasonable": 0,
    }
    for rec in trace:
        pid = str(rec.get("position_id", ""))
        gt = str(gt_by_id.get(pid, "")).strip().lower()
        mv = str(rec.get("selected_move", "")).strip().lower()
        if rec.get("fallback_used"):
            counts["illegal_or_format_failure"] += 1
        elif gt and mv == gt:
            counts["correct"] += 1
        elif not rec.get("legal_on_first_try", True):
            counts["illegal_or_format_failure"] += 1
        else:
            loss = (cp_losses or {}).get(pid)
            if loss is not None and loss <= blunder_cp_threshold:
                counts["wrong_but_reasonable"] += 1
            else:
                counts["legal_blunder"] += 1
    return counts

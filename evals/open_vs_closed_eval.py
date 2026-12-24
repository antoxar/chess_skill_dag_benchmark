"""Reproducible Open-vs-Closed x Flat-vs-DAG evaluation harness.

Implements the full experimental matrix:
  - Arms: {flat, flat_with_tools, dag_no_tools, dag} (including no-tools track)
  - Fixed seed sampling + pinned puzzle_set_sha256
  - Serving metadata tracking (model, open/closed class, quantization, serving_stack, reasoning_effort)
  - 95% Wilson CIs, paired McNemar p-values, 3-way failure breakdown, total tokens (in+out)
  - Optional Stockfish centipawn-margin scoring when `stockfish` is available
  - Interaction summary: how much of the open-vs-closed accuracy gap DAG closes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.metrics import classify_failure_types, compute_metrics, paired_mcnemar, wilson_ci
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client


@dataclass(frozen=True)
class ModelSpec:
    name: str
    group: str  # "open" | "closed"
    serving_stack: str = "mock"
    quantization: str = "none"
    reasoning_effort: str = "medium"


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("mock-open-qwen", "open", serving_stack="ollama", quantization="Q4_K_M", reasoning_effort="none"),
    ModelSpec("mock-closed-sonnet", "closed", serving_stack="anthropic_api", quantization="fp16", reasoning_effort="medium"),
)


def sample_puzzles(puzzles_path: Path, *, n: int, seed: int) -> tuple[list[dict[str, Any]], str]:
    raw_bytes = puzzles_path.read_bytes()
    dataset_sha = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"
    all_puzzles = json.loads(raw_bytes.decode("utf-8"))
    is_sequential = any("game_id" in p or p.get("reset_router") is False for p in all_puzzles)
    rng = random.Random(seed)
    if n >= len(all_puzzles):
        sampled = list(all_puzzles)
        if not is_sequential:
            rng.shuffle(sampled)
    elif is_sequential:
        sampled = list(all_puzzles[:n])
    else:
        sampled = rng.sample(all_puzzles, n)
    return sampled, dataset_sha


def _score_cp_with_stockfish(
    fen: str,
    selected_move: str,
    *,
    engine_path: str,
    nodes: int = 20000,
) -> float | None:
    try:
        import chess
        import chess.engine
    except ImportError:
        return None
    if not selected_move:
        return None
    try:
        board = chess.Board(fen)
        mv = chess.Move.from_uci(selected_move)
        if mv not in board.legal_moves:
            return None
        with chess.engine.SimpleEngine.popen_uci(engine_path) as eng:
            best_info = eng.analyse(board, chess.engine.Limit(nodes=nodes))
            best_cp = best_info["score"].pov(board.turn).score(mate_score=10000)
            board.push(mv)
            after_info = eng.analyse(board, chess.engine.Limit(nodes=nodes))
            # Negate because board.turn flipped after pushing selected_move
            after_cp = -after_info["score"].pov(board.turn).score(mate_score=10000)
            if best_cp is None or after_cp is None:
                return None
            return float(max(0, best_cp - after_cp))
    except Exception:
        return None


def _summarize_by_game_type_and_context(
    trace: list[dict[str, Any]],
    puzzles: list[dict[str, Any]],
    gt_by_id: dict[str, str],
    cp_losses: dict[str, float],
    cp_margin: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute per-game-type accuracy/tokens and sequential context-factor metrics."""
    gtype_by_id = {str(p.get("id", "")): str(p.get("game_type", "")) for p in puzzles}
    buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in trace:
        pid = str(rec.get("position_id", ""))
        gt = str(rec.get("game_type") or gtype_by_id.get(pid) or "unknown")
        buckets.setdefault(gt, []).append(rec)

    by_game_type: dict[str, Any] = {}
    for gt, recs in sorted(buckets.items()):
        correct = sum(
            1
            for r in recs
            if not r.get("fallback_used")
            and str(r.get("selected_move", "")).strip().lower() == gt_by_id.get(str(r.get("position_id", "")), "")
        )
        n_gt = len(recs)
        tokens_in = sum(int(r.get("tokens_in_total", 0)) for r in recs)
        sf_ok = (
            sum(
                1
                for r in recs
                if not r.get("fallback_used")
                and cp_losses.get(str(r.get("position_id", "")), 9999.0) <= cp_margin
            )
            if cp_losses
            else None
        )
        avg_cp = (
            round(
                sum(cp_losses.get(str(r.get("position_id", "")), 0.0) for r in recs) / max(1, n_gt),
                1,
            )
            if cp_losses
            else None
        )
        by_game_type[gt] = {
            "total": n_gt,
            "correct": correct,
            "accuracy": round(correct / max(1, n_gt), 4),
            "sf_within_margin_correct": sf_ok,
            "avg_cp_loss": avg_cp,
            "avg_tokens_in": round(tokens_in / max(1, n_gt), 1),
        }

    mid = max(1, len(trace) // 2)
    first_half = trace[:mid]
    second_half = trace[mid:] or trace[:mid]
    color_buckets: dict[str, list[dict[str, Any]]] = {"white": [], "black": []}
    for rec in trace:
        col = "white" if " w " in str(rec.get("fen", "")) else "black"
        color_buckets[col].append(rec)
    by_color = {}
    for col, recs in color_buckets.items():
        col_ok = sum(
            1
            for r in recs
            if not r.get("fallback_used")
            and str(r.get("selected_move", "")).strip().lower() == gt_by_id.get(str(r.get("position_id", "")), "")
        )
        by_color[col] = {
            "total": len(recs),
            "correct": col_ok,
            "accuracy": round(col_ok / max(1, len(recs)), 4),
        }
    context_factor = {
        "eviction_events": sum(len(r.get("evicted_on_transition") or []) for r in trace),
        "handoff_used_count": sum(1 for r in trace if r.get("handoff_in") is not None),
        "by_color": by_color,
        "avg_tokens_in_first_half": round(
            sum(int(r.get("tokens_in_total", 0)) for r in first_half) / max(1, len(first_half)), 1
        ),
        "avg_tokens_in_second_half": round(
            sum(int(r.get("tokens_in_total", 0)) for r in second_half) / max(1, len(second_half)), 1
        ),
        "peak_tokens_in_branch": max((int(r.get("peak_tokens_in_branch", 0)) for r in trace), default=0),
    }
    return by_game_type, context_factor


def run_open_vs_closed_eval(
    *,
    puzzles_path: Path,
    n: int = 20,
    seed: int = 42,
    arms: tuple[str, ...] = ("flat", "flat_with_tools", "dag_no_tools", "dag"),
    models: tuple[ModelSpec, ...] = DEFAULT_MODELS,
    mock: bool = True,
    use_stockfish: bool = False,
    cp_margin: float = 30.0,
    use_opening_book: bool = True,
    color_filter: str = "all",
    escalation_reasoning: bool = False,
    reasoning_all: bool = False,
) -> dict[str, Any]:
    puzzles, dataset_sha = sample_puzzles(puzzles_path, n=n, seed=seed)
    if color_filter in ("white", "black"):
        tok = " w " if color_filter == "white" else " b "
        puzzles = [{**p, "reset_router": True} for p in puzzles if tok in str(p.get("fen", ""))]
    gt_by_id = {
        str(p.get("id", "")): str(p.get("ground_truth_best_uci", "")).strip().lower()
        for p in puzzles
    }
    sf_path = (
        (shutil.which("stockfish") or (".venv/bin/stockfish" if Path(".venv/bin/stockfish").exists() else None))
        if use_stockfish
        else None
    )

    results_by_model: dict[str, Any] = {}
    for mspec in models:
        cfg = LLMConfig.from_env(mock_override=bool(mock))
        cfg = LLMConfig(
            mock=cfg.mock,
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            model=mspec.name,
            escalation_model=mspec.name,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.timeout_s,
            reasoning_enabled=True if reasoning_all else (False if mspec.reasoning_effort == "none" else None),
            escalation_reasoning_enabled=True if (escalation_reasoning or reasoning_all) else None,
        )
        arm_reports: dict[str, Any] = {}
        arm_traces: dict[str, list[dict[str, Any]]] = {}

        for arm in arms:
            router = Router(
                Path(__file__).resolve().parent.parent / "skills",
                Path(__file__).resolve().parent.parent / "data" / "opening_book.json",
                use_opening_book=use_opening_book,
            )
            runner = DAGRunner(router=router, client=build_llm_client(cfg), config=cfg)
            trace = runner.run_positions(puzzles, mode=arm, run_id=f"{mspec.name}_{arm}")
            arm_traces[arm] = trace

            cp_losses: dict[str, float] = {}
            if sf_path:
                for rec in trace:
                    loss = _score_cp_with_stockfish(
                        str(rec["fen"]),
                        str(rec.get("selected_move", "")),
                        engine_path=sf_path,
                    )
                    if loss is not None:
                        cp_losses[str(rec.get("position_id", ""))] = loss

            m = compute_metrics(trace, puzzles)
            correct = int(m.get("puzzle_correct") or 0)
            total = int(m.get("puzzle_total") or len(puzzles))
            ci_lo, ci_hi = wilson_ci(correct, total)
            total_tokens_all = int(m["total_tokens_in"]) + int(m["total_tokens_out"])
            fallback_pids = {str(r.get("position_id", "")) for r in trace if r.get("fallback_used")}
            sf_within_margin = (
                sum(
                    1
                    for pid in gt_by_id
                    if pid not in fallback_pids and cp_losses.get(pid, 9999.0) <= cp_margin
                )
                if sf_path
                else None
            )
            by_game_type, context_factor = _summarize_by_game_type_and_context(
                trace, puzzles, gt_by_id, cp_losses, cp_margin
            )

            arm_reports[arm] = {
                "accuracy": m["puzzle_accuracy"],
                "correct": correct,
                "total": total,
                "wilson_95_ci": [ci_lo, ci_hi],
                "sf_within_margin_correct": sf_within_margin,
                "total_tokens_in": m["total_tokens_in"],
                "total_tokens_out": m["total_tokens_out"],
                "total_tokens_all": total_tokens_all,
                "avg_tokens_all_per_decision": round(total_tokens_all / max(1, total), 2),
                "fallback_rate": m["fallback_rate"],
                "failure_breakdown": classify_failure_types(trace, gt_by_id, cp_losses=cp_losses or None),
                "by_game_type": by_game_type,
                "context_factor": context_factor,
            }

        paired_flat_vs_dag = (
            paired_mcnemar(arm_traces["flat"], arm_traces["dag"], gt_by_id)
            if "flat" in arm_traces and "dag" in arm_traces
            else None
        )
        paired_flat_with_graph_vs_dag = (
            paired_mcnemar(arm_traces["flat_with_graph"], arm_traces["dag"], gt_by_id)
            if "flat_with_graph" in arm_traces and "dag" in arm_traces
            else None
        )
        paired_no_tools = (
            paired_mcnemar(arm_traces["flat"], arm_traces["dag_no_tools"], gt_by_id)
            if "flat" in arm_traces and "dag_no_tools" in arm_traces
            else None
        )
        overall_by_game_type: dict[str, dict[str, Any]] = {}
        for gt in sorted({g for rep in arm_reports.values() for g in rep.get("by_game_type", {})}):
            gt_total = sum(rep["by_game_type"][gt]["total"] for rep in arm_reports.values() if gt in rep.get("by_game_type", {}))
            gt_correct = sum(rep["by_game_type"][gt]["correct"] for rep in arm_reports.values() if gt in rep.get("by_game_type", {}))
            overall_by_game_type[gt] = {
                "total": gt_total,
                "correct": gt_correct,
                "accuracy": round(gt_correct / max(1, gt_total), 4),
            }
        disagreements_flat_vs_dag: list[dict[str, Any]] = []
        if "flat" in arm_traces and "dag" in arm_traces:
            dag_by_id = {str(r.get("position_id", "")): r for r in arm_traces["dag"]}
            for fr in arm_traces["flat"]:
                pid = str(fr.get("position_id", ""))
                dr = dag_by_id.get(pid)
                if dr is None:
                    continue
                fm = str(fr.get("selected_move", "")).strip().lower()
                dm = str(dr.get("selected_move", "")).strip().lower()
                gt = gt_by_id.get(pid, "")
                if fm != dm:
                    arb = dr.get("arbiter") or {}
                    disagreements_flat_vs_dag.append({
                        "id": pid,
                        "ply": dr.get("ply"),
                        "color": "white" if " w " in str(dr.get("fen", "")) else "black",
                        "game_type": dr.get("game_type"),
                        "fen": dr.get("fen"),
                        "gt": gt,
                        "flat_move": fm,
                        "dag_move": dm,
                        "flat_correct": fm == gt,
                        "dag_correct": dm == gt,
                        "dag_winner_branch": dr.get("winner_branch"),
                        "dag_arbiter_reason": arb.get("reason"),
                        "dag_active_branches": dr.get("active_branches"),
                        "handoff_used": dr.get("handoff_in") is not None,
                    })

        results_by_model[mspec.name] = {
            "group": mspec.group,
            "serving_stack": mspec.serving_stack,
            "quantization": mspec.quantization,
            "reasoning_effort": mspec.reasoning_effort,
            "arms": arm_reports,
            "overall_by_game_type": overall_by_game_type,
            "paired_mcnemar_flat_vs_dag": paired_flat_vs_dag,
            "paired_mcnemar_flat_with_graph_vs_dag": paired_flat_with_graph_vs_dag,
            "paired_mcnemar_flat_vs_dag_no_tools": paired_no_tools,
            "disagreements_flat_vs_dag": disagreements_flat_vs_dag,
        }

    # Compute Open vs Closed interaction (only when both groups are present)
    open_models = [v for v in results_by_model.values() if v["group"] == "open"]
    closed_models = [v for v in results_by_model.values() if v["group"] == "closed"]
    interaction: dict[str, Any] = {}
    if open_models and closed_models and "flat" in arms and "dag" in arms:
        open_flat = sum(m["arms"]["flat"]["accuracy"] or 0.0 for m in open_models) / len(open_models)
        closed_flat = sum(m["arms"]["closed" if False else "flat"]["accuracy"] or 0.0 for m in closed_models) / len(closed_models)
        open_dag = sum(m["arms"]["dag"]["accuracy"] or 0.0 for m in open_models) / len(open_models)
        closed_dag = sum(m["arms"]["dag"]["accuracy"] or 0.0 for m in closed_models) / len(closed_models)
        gap_flat = round(closed_flat - open_flat, 4)
        gap_dag = round(closed_dag - open_dag, 4)
        interaction = {
            "open_flat_acc": round(open_flat, 4),
            "closed_flat_acc": round(closed_flat, 4),
            "open_dag_acc": round(open_dag, 4),
            "closed_dag_acc": round(closed_dag, 4),
            "gap_flat": gap_flat,
            "gap_dag": gap_dag,
            "gap_closed_by_dag_pct": round(((gap_flat - gap_dag) / gap_flat) * 100.0, 1) if gap_flat > 1e-9 else 0.0,
        }

    return {
        "puzzles_path": str(puzzles_path),
        "puzzle_set_sha256": dataset_sha,
        "seed": seed,
        "n_sampled": len(puzzles),
        "mock": mock,
        "stockfish_used": bool(sf_path),
        "arms": list(arms),
        "models": results_by_model,
        "open_vs_closed_interaction": interaction,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open-vs-Closed x Flat-vs-DAG evaluation harness.")
    parser.add_argument("--puzzles", type=Path, default=Path("data/lichess_100_puzzles.json"))
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--stockfish", action="store_true")
    parser.add_argument("--open-model", default=None, help="Live open-weights model ID")
    parser.add_argument("--closed-model", default=None, help="Live closed model ID")
    parser.add_argument("--models", default=None, help="Comma-separated list of live model IDs")
    parser.add_argument("--arms", default=None, help="Comma-separated list of arms (e.g. flat,dag)")
    parser.add_argument("--no-opening-book", action="store_true", help="Let the model play openings instead of 0-LLM book lookup")
    parser.add_argument("--color", default="all", choices=["all", "white", "black"], help="Filter positions by side to move")
    parser.add_argument("--escalation-reasoning", action="store_true", help="Enable reasoning only on DAG escalation arbiter calls")
    parser.add_argument("--reasoning", action="store_true", help="Enable reasoning on all calls (both flat and DAG)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    models = DEFAULT_MODELS
    effort_label = "enabled" if args.reasoning else "none"
    if not args.mock and args.models:
        selected = []
        for mid in [x.strip() for x in args.models.split(",") if x.strip()]:
            if mid.startswith("agy:"):
                selected.append(ModelSpec(mid, "closed", serving_stack="antigravity_cli", quantization="unknown", reasoning_effort=effort_label))
            else:
                grp = "open" if any(k in mid.lower() for k in ("qwen", "llama", "deepseek", "mistral", "gemma", "nemotron")) else "closed"
                selected.append(ModelSpec(mid, grp, serving_stack="openrouter", quantization="api" if grp == "open" else "unknown", reasoning_effort=effort_label))
        models = tuple(selected)
    elif not args.mock and (args.open_model or args.closed_model):
        selected = []
        if args.open_model:
            selected.append(ModelSpec(args.open_model, "open", serving_stack="openrouter", quantization="api", reasoning_effort=effort_label))
        if args.closed_model:
            selected.append(ModelSpec(args.closed_model, "closed", serving_stack="openrouter", quantization="unknown", reasoning_effort=effort_label))
        models = tuple(selected)

    arms = tuple(x.strip() for x in args.arms.split(",") if x.strip()) if args.arms else ("flat", "flat_with_tools", "dag_no_tools", "dag")
    report = run_open_vs_closed_eval(
        puzzles_path=args.puzzles,
        n=args.n,
        seed=args.seed,
        arms=arms,
        models=models,
        mock=bool(args.mock),
        use_stockfish=bool(args.stockfish),
        use_opening_book=not bool(args.no_opening_book),
        color_filter=args.color,
        escalation_reasoning=bool(args.escalation_reasoning),
        reasoning_all=bool(args.reasoning),
    )
    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

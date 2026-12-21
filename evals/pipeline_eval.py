"""Run and compare 3 separately configured per-stage evaluation modes."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.metrics import compute_metrics
from src.patterns import format_stage_context
from src.router import Router
from src.runner import DAGRunner, LLMConfig, build_llm_client
from src.trace import TraceWriter

DEFAULT_CONFIGS_PATH = Path("configs/eval_modes.json")


def load_eval_modes(configs_path: str | Path = DEFAULT_CONFIGS_PATH) -> dict[str, Any]:
    return json.loads(Path(configs_path).read_text(encoding="utf-8"))


def export_blind_prompt(
    mode_name: str,
    mode_cfg: dict[str, Any],
    puzzles: list[dict[str, Any]],
    router: Router,
) -> tuple[str, int]:
    """Build a blind prompt (NO ground truth) matching a mode's exact per-stage config."""
    unique_skills: set[str] = set()
    blocks: list[str] = []
    for p in puzzles:
        router.reset()
        plan = router.plan(p["fen"], ply=int(p["ply"]))
        stage_cfg = dict(mode_cfg.get(plan.phase, {}))
        max_b = int(stage_cfg.get("max_branches", len(plan.active_branches)))
        active = plan.active_branches[: max(1, max_b)]
        unique_skills.update(active)

        # For blind batch export, show the richest context enabled for this stage across active branches.
        best_branch = "tactics_forcing" if "tactics_forcing" in active else (active[0] if active else "")
        ctx = format_stage_context(p["fen"], plan.phase, best_branch, stage_cfg)
        blocks.append(
            f"## {p['puzzle_id']} (phase={plan.phase}, active_skills={active})\n"
            f"FEN: {p['fen']}\n"
            f"{ctx}\n"
            f"legal_moves: {' '.join(plan.features.legal_moves_uci)}\n"
        )

    skill_section = "\n\n".join(router.skill_texts[s] for s in sorted(unique_skills))
    prompt = "\n".join(
        [
            "Do NOT call any tools or read any files. Solve solely from this prompt.",
            f"Evaluation mode: {mode_name} — {mode_cfg.get('description', '')}",
            "Use ONLY the provided active skills, patterns, combination graph, and historical motifs to choose the single best legal UCI move for each puzzle.",
            'Return ONLY a strict JSON object mapping puzzle_id -> {"move": "<uci>", "confidence": <0.0-1.0>}.',
            "",
            "# UNIQUE ACTIVE SKILLS",
            skill_section,
            "",
            "# PUZZLES",
            "\n".join(blocks),
        ]
    )
    return prompt, max(1, len(prompt) // 4)


def run_mode(
    mode_name: str,
    mode_cfg: dict[str, Any],
    puzzles: list[dict[str, Any]],
    mock: bool | None = None,
    traces_dir: str | Path = "traces",
    skills_dir: str | Path = "skills",
    opening_book_path: str | Path = "data/opening_book.json",
) -> dict[str, Any]:
    config = LLMConfig.from_env(mock_override=mock)
    router = Router(skills_dir, opening_book_path)
    runner = DAGRunner(
        router=router,
        client=build_llm_client(config),
        config=config,
        stage_configs=mode_cfg,
    )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trace_path = Path(traces_dir) / f"mode_{mode_name}_{run_id}.jsonl"
    records: list[dict[str, Any]] = []

    with TraceWriter(trace_path) as writer:
        for p in puzzles:
            router.reset()
            rec, _ = runner.run_dag_step(
                fen=p["fen"],
                ply=int(p["ply"]),
                move_history=p.get("move_history"),
                handoff_in=None,
                position_id=str(p["id"]),
            )
            rec["eval_mode"] = mode_name
            rec["run_id"] = f"mode_{mode_name}_{run_id}"
            records.append(rec)
            writer.write(rec)

    metrics = compute_metrics(records, puzzles)
    by_phase: dict[str, dict[str, Any]] = {}
    for rec in records:
        ph = str(rec.get("phase", "unknown"))
        by_phase.setdefault(ph, {"count": 0, "tokens_in": 0, "fallbacks": 0})
        by_phase[ph]["count"] += 1
        by_phase[ph]["tokens_in"] += int(rec.get("tokens_in_total", 0))
        by_phase[ph]["fallbacks"] += 1 if rec.get("fallback_used") else 0

    return {
        "mode": mode_name,
        "trace_path": str(trace_path),
        "metrics": metrics,
        "by_phase": by_phase,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 3 separately configured DAG eval modes.")
    parser.add_argument(
        "--mode",
        default="all",
        help="economy_fast | balanced_dag | deep_tactical_graph | all",
    )
    parser.add_argument("--configs", default=str(DEFAULT_CONFIGS_PATH))
    parser.add_argument("--puzzles", default="data/lichess_hard_puzzles.json")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--traces-dir", default="traces")
    parser.add_argument("--export-blind-dir", default=None)
    args = parser.parse_args(argv)

    all_modes = load_eval_modes(args.configs)
    puzzles = json.loads(Path(args.puzzles).read_text(encoding="utf-8"))
    selected_names = list(all_modes.keys()) if args.mode == "all" else [args.mode]

    router = Router("skills", "data/opening_book.json")
    for name in selected_names:
        cfg = all_modes[name]
        if args.export_blind_dir:
            out_dir = Path(args.export_blind_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            prompt, est_tok = export_blind_prompt(name, cfg, puzzles, router)
            out_file = out_dir / f"mode_{name}_prompt.txt"
            out_file.write_text(prompt, encoding="utf-8")
            print(f"Exported {name}: {out_file} (est_tokens={est_tok})")

        res = run_mode(name, cfg, puzzles, mock=True if args.mock else None, traces_dir=args.traces_dir)
        m = res["metrics"]
        acc_str = (
            f"{m['puzzle_correct']}/{m['puzzle_total']} ({(m['puzzle_accuracy'] or 0)*100:.1f}%)"
            if m["puzzle_accuracy"] is not None
            else "n/a"
        )
        print(
            f"[{name}] acc={acc_str} fb_rate={m['fallback_rate']:.2f} "
            f"avg_tok_in={m['avg_tokens_in_total']:.0f} peak_tok={m['peak_tokens_in_branch']} "
            f"by_phase={res['by_phase']} trace={res['trace_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

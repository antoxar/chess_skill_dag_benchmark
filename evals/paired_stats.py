"""Compute paired McNemar tests, stratified bootstrap CIs, and token parity from 3-arm trace JSONs."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

DEFAULT_3ARM_TRACES: tuple[str, ...] = (
    "traces/reason_40_3_flash_3arm.json",
    "traces/reason_40_gpt41_mini_3arm.json",
    "traces/reason_40_haiku_45_3arm.json",
    "traces/reason_40_deepseek_chat_3arm.json",
    "traces/reason_40_flash_lite_3arm.json",
    "traces/reason_40_llama_70b_3arm.json",
    "traces/reason_40_gpt4o_mini_3arm.json",
    "traces/reason_40_nemotron_lightning_3arm.json",
    "traces/reason_40_gemma_4b_3arm.json",
    "traces/reason_40_gpt41_nano_3arm.json",
)

DEFAULT_ESC_PAIRS: tuple[tuple[str, str], ...] = (
    ("traces/reason_40_3_flash_3arm.json", "traces/esc_reason_40_3_flash_dag.json"),
    ("traces/reason_40_haiku_45_3arm.json", "traces/esc_reason_40_haiku_45_dag.json"),
    ("traces/reason_40_flash_lite_3arm.json", "traces/esc_reason_40_flash_lite_dag.json"),
    ("traces/reason_40_nemotron_lightning_3arm.json", "traces/esc_reason_40_nemotron_dag.json"),
)


def exact_mcnemar_p(a_only: int, b_only: int) -> float:
    """Two-sided exact binomial McNemar p-value over discordant pairs."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** (n - 1))
    return round(min(1.0, p), 6)


def stratified_paired_bootstrap_delta(
    model_tables: list[dict[str, int]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Stratified paired bootstrap 95% CI for (b_correct - a_correct) / total across models."""
    rng = random.Random(seed)
    total_n = sum(
        t["both_correct"] + t["a_only_correct"] + t["b_only_correct"] + t["both_wrong"]
        for t in model_tables
    )
    observed_delta = (
        sum(t["b_only_correct"] - t["a_only_correct"] for t in model_tables) / total_n
    )

    deltas: list[float] = []
    # Pre-build per-model pair delta arrays (+1 if b_only, -1 if a_only, 0 otherwise)
    strata: list[list[int]] = []
    for t in model_tables:
        arr = (
            [0] * t["both_correct"]
            + [-1] * t["a_only_correct"]
            + [1] * t["b_only_correct"]
            + [0] * t["both_wrong"]
        )
        strata.append(arr)

    for _ in range(n_boot):
        diff_sum = 0
        for arr in strata:
            n = len(arr)
            diff_sum += sum(arr[rng.randrange(n)] for _ in range(n))
        deltas.append(diff_sum / total_n)

    deltas.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "observed_delta_pp": round(observed_delta * 100.0, 2),
        "ci95_low_pp": round(deltas[lo_idx] * 100.0, 2),
        "ci95_high_pp": round(deltas[hi_idx] * 100.0, 2),
        "n_boot": n_boot,
    }


def analyze_cohort(
    trace_paths: list[Path],
    esc_pairs: list[tuple[Path, Path]] | None = None,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired McNemar, stratified bootstrap CIs, and token parity over trace JSONs."""
    per_model: list[dict[str, Any]] = []
    fg_tables: list[dict[str, int]] = []
    flat_tables: list[dict[str, int]] = []
    tokens: dict[str, dict[str, int]] = {
        arm: {"in": 0, "out": 0, "all": 0, "correct": 0, "total": 0}
        for arm in ("flat", "flat_with_graph", "dag")
    }

    for path in trace_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        mname, mdata = next(iter(data["models"].items()))
        mc_fg = mdata["paired_mcnemar_flat_with_graph_vs_dag"]
        mc_flat = mdata["paired_mcnemar_flat_vs_dag"]
        fg_tables.append(mc_fg)
        flat_tables.append(mc_flat)

        for arm in ("flat", "flat_with_graph", "dag"):
            a = mdata["arms"][arm]
            tokens[arm]["in"] += int(a["total_tokens_in"])
            tokens[arm]["out"] += int(a["total_tokens_out"])
            tokens[arm]["all"] += int(a["total_tokens_all"])
            tokens[arm]["correct"] += int(a["correct"])
            tokens[arm]["total"] += int(a["total"])

        per_model.append(
            {
                "model": mname,
                "flat_with_graph_vs_dag": mc_fg,
                "flat_vs_dag": mc_flat,
            }
        )

    def _sum_tables(tables: list[dict[str, int]]) -> dict[str, Any]:
        agg = {
            k: sum(t[k] for t in tables)
            for k in ("both_correct", "a_only_correct", "b_only_correct", "both_wrong")
        }
        agg["n_paired"] = sum(agg.values())
        agg["p_value"] = exact_mcnemar_p(agg["a_only_correct"], agg["b_only_correct"])
        return agg

    fg_cohort = _sum_tables(fg_tables)
    flat_cohort = _sum_tables(flat_tables)

    non_gemma = [r["flat_with_graph_vs_dag"] for r in per_model if "gemma-3-4b-it" not in r["model"]]
    fg_without_gemma = _sum_tables(non_gemma) if non_gemma else None

    fg_tok = tokens["flat_with_graph"]
    dag_tok = tokens["dag"]
    token_parity = {
        "flat_with_graph": fg_tok,
        "dag": dag_tok,
        "delta_in_pct": round((dag_tok["in"] - fg_tok["in"]) / fg_tok["in"] * 100.0, 1),
        "delta_out_pct": round((dag_tok["out"] - fg_tok["out"]) / fg_tok["out"] * 100.0, 1),
        "delta_all_pct": round((dag_tok["all"] - fg_tok["all"]) / fg_tok["all"] * 100.0, 1),
    }

    esc_summary: dict[str, Any] | None = None
    if esc_pairs:
        e_fg = {"in": 0, "out": 0, "all": 0, "correct": 0, "total": 0}
        e_dag = {"in": 0, "out": 0, "all": 0, "correct": 0, "total": 0}
        e_esc = {"in": 0, "out": 0, "all": 0, "correct": 0, "total": 0}
        for base_p, esc_p in esc_pairs:
            bd = json.loads(base_p.read_text(encoding="utf-8"))
            ed = json.loads(esc_p.read_text(encoding="utf-8"))
            _, bm = next(iter(bd["models"].items()))
            _, em = next(iter(ed["models"].items()))
            for bucket, src in (
                (e_fg, bm["arms"]["flat_with_graph"]),
                (e_dag, bm["arms"]["dag"]),
                (e_esc, em["arms"]["dag"]),
            ):
                bucket["in"] += int(src["total_tokens_in"])
                bucket["out"] += int(src["total_tokens_out"])
                bucket["all"] += int(src["total_tokens_all"])
                bucket["correct"] += int(src["correct"])
                bucket["total"] += int(src["total"])
        esc_summary = {
            "flat_with_graph": e_fg,
            "dag_branch_reasoning": e_dag,
            "dag_escalation_reasoning": e_esc,
            "esc_delta_in_pct": round((e_esc["in"] - e_fg["in"]) / e_fg["in"] * 100.0, 1),
            "esc_delta_out_pct": round((e_esc["out"] - e_fg["out"]) / e_fg["out"] * 100.0, 1),
            "esc_delta_all_pct": round((e_esc["all"] - e_fg["all"]) / e_fg["all"] * 100.0, 1),
            "branch_reas_delta_out_pct": round((e_dag["out"] - e_fg["out"]) / e_fg["out"] * 100.0, 1),
        }

    return {
        "per_model": per_model,
        "cohort_flat_with_graph_vs_dag": fg_cohort,
        "cohort_flat_with_graph_vs_dag_without_gemma_4b": fg_without_gemma,
        "cohort_flat_vs_dag": flat_cohort,
        "bootstrap_flat_with_graph_vs_dag": stratified_paired_bootstrap_delta(
            fg_tables, n_boot=n_boot, seed=seed
        ),
        "token_parity": token_parity,
        "escalation_parity": esc_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired McNemar and bootstrap stats on 3-arm traces.")
    parser.add_argument("--traces", nargs="*", default=list(DEFAULT_3ARM_TRACES))
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    trace_paths = [root / p if not Path(p).is_absolute() else Path(p) for p in args.traces]
    esc_pairs = [(root / a, root / b) for a, b in DEFAULT_ESC_PAIRS if (root / a).exists() and (root / b).exists()]
    report = analyze_cohort(trace_paths, esc_pairs or None, n_boot=args.n_boot, seed=args.seed)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

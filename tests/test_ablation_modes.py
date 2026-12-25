"""Tests for router_only, graph_auto_override, and paired_stats."""

from __future__ import annotations

from pathlib import Path

from evals.paired_stats import DEFAULT_3ARM_TRACES, analyze_cohort, exact_mcnemar_p
from src.router import Router
from src.runner import DAGRunner, LLMConfig, MockLLMClient

ROOT = Path(__file__).resolve().parent.parent


def _build_runner(*, use_opening_book: bool = False) -> DAGRunner:
    router = Router(
        ROOT / "skills",
        ROOT / "data" / "opening_book.json",
        use_opening_book=use_opening_book,
    )
    return DAGRunner(router=router, client=MockLLMClient(), config=LLMConfig(mock=True))


def test_router_only_runs_single_routed_branch() -> None:
    runner = _build_runner()
    positions = [
        {
            "id": "mid_1",
            "ply": 24,
            "fen": "r1bq1rk1/ppp2ppp/2n2n2/2bp4/3P4/2NBPN2/PPP2PPP/R1BQ1RK1 w - - 0 8",
            "reset_router": True,
        }
    ]
    records = runner.run_positions(positions, mode="router_only")
    assert len(records) == 1
    rec = records[0]
    assert rec["mode"] == "router_only"
    assert rec["source"] == "router_only_llm"
    assert len(rec["active_branches"]) == 1
    assert len(rec["branch_results"]) == 1
    assert rec["escalation_triggered"] is False
    assert rec["arbiter"]["reason"] == "router_only_single_call"


def test_graph_auto_override_skips_llm_on_verified_win() -> None:
    runner = _build_runner()
    # Mate-in-1 / forced tactical win position (Qh5# or Qxf7#)
    positions = [
        {
            "id": "win_1",
            "ply": 10,
            "fen": "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            "reset_router": True,
        }
    ]
    records = runner.run_positions(positions, mode="graph_auto_override")
    assert len(records) == 1
    rec = records[0]
    assert rec["mode"] == "graph_auto_override"
    assert rec["source"] == "graph_auto_override"
    assert rec["arbiter"]["reason"] == "verified_win_override"
    assert rec["selected_move"] == "h5f7"
    assert rec["tokens_in_total"] == 0
    assert rec["tokens_out_total"] == 0
    assert rec["branch_results"] == []


def test_graph_auto_override_falls_back_to_dag_when_no_verified_win() -> None:
    runner = _build_runner()
    positions = [
        {
            "id": "quiet_1",
            "ply": 1,
            "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "reset_router": True,
        }
    ]
    records = runner.run_positions(positions, mode="graph_auto_override")
    assert len(records) == 1
    rec = records[0]
    assert rec["mode"] == "graph_auto_override"
    assert rec["source"] != "graph_auto_override"
    assert len(rec["branch_results"]) >= 1


def test_paired_stats_cohort_computation() -> None:
    assert exact_mcnemar_p(21, 37) == 0.04794
    paths = [ROOT / p for p in DEFAULT_3ARM_TRACES]
    report = analyze_cohort(paths, n_boot=500, seed=42)
    fg = report["cohort_flat_with_graph_vs_dag"]
    assert fg["n_paired"] == 400
    assert fg["a_only_correct"] == 21
    assert fg["b_only_correct"] == 37
    assert fg["p_value"] == 0.04794
    assert report["token_parity"]["delta_in_pct"] == -49.4
    assert report["token_parity"]["delta_out_pct"] == 94.0
    assert report["token_parity"]["delta_all_pct"] == -26.3

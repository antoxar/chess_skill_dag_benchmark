"""Deterministic contract tests for chess-skill-dag-benchmark (no network calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import pytest

from evals.metrics import compute_metrics
from src.arbiter import Arbiter
from src.features import extract_features
from src.frame import (
    FIXED_PREFIX,
    SUMMARY_MAX_CHARS,
    BranchResult,
    EvictedSkillLeakError,
    TypedHandoff,
    assert_no_evicted_leak,
    build_isolated_frame,
)
from src.replay import replay_node
from src.router import Router
from src.runner import DAGRunner, LLMConfig, MockLLMClient
from src.trace import find_first_divergence

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"
BOOK_PATH = REPO_ROOT / "data" / "opening_book.json"
POSITIONS_PATH = REPO_ROOT / "data" / "positions.json"


def _make_branch(
    branch_id: str,
    move: str,
    confidence: float,
    skill_hash: str = "sha256:deadbeef",
    plan: str = "Improve piece activity.",
) -> BranchResult:
    return BranchResult(
        branch_id=branch_id,
        skill_hash=skill_hash,
        move=move,
        plan=plan,
        threat="Watch forcing lines.",
        refutation="Defend actively.",
        confidence=confidence,
        legal_on_first_try=True,
        fallback_used=False,
        tokens_in=100,
        tokens_out=40,
        latency_ms=1.0,
    )


def test_opening_book_hit_uses_zero_llm_calls_and_zero_tokens() -> None:
    router = Router(SKILLS_DIR, BOOK_PATH)
    mock_client = MockLLMClient()
    config = LLMConfig(mock=True)
    runner = DAGRunner(router=router, client=mock_client, config=config)

    start_fen = chess.Board().fen()
    record, handoff = runner.run_dag_step(start_fen, ply=0, move_history=[], position_id="start")

    assert record["source"] == "opening_book"
    assert record["tokens_in_total"] == 0
    assert record["tokens_out_total"] == 0
    assert record["peak_tokens_in_branch"] == 0
    assert record["legal_on_first_try"] is True
    assert record["fallback_used"] is False
    assert record["selected_move"] == "e2e4"
    assert mock_client.call_count == 0
    assert handoff.last_move == "e2e4"


def test_router_transitions_and_eviction_on_queens_and_phases() -> None:
    router = Router(SKILLS_DIR, BOOK_PATH)

    # Start in opening (not in book) -> opening_principles + open_game + tactics_forcing
    b_open = chess.Board()
    for m in ("e4", "e5", "Nf3", "Nc6", "Bc4"):
        b_open.push_san(m)
    p_open = router.plan(b_open.fen(), ply=5, move_history=["e4", "e5", "Nf3", "Nc6", "Bc4"])
    assert p_open.active_branches == ["opening_principles", "open_game", "tactics_forcing"]

    # Exit opening into 2-queen middlegame
    fen_2q = "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    p_2q = router.plan(fen_2q, ply=14)
    assert "exited_opening" in p_2q.events
    assert "opening_principles" in p_2q.evicted_on_transition
    assert "open_game" in p_2q.evicted_on_transition
    assert p_2q.active_branches == ["middlegame_attack", "tactics_forcing"]

    # Transition queens 2 -> 1
    fen_1q = "r4rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w - - 0 16"
    p_1q = router.plan(fen_1q, ply=16)
    assert "single_queen_asymmetry" in p_1q.events
    assert "middlegame_attack" in p_1q.evicted_on_transition
    assert p_1q.active_branches == ["single_queen_asymmetry", "tactics_forcing"]

    # Reset and test queens 2 -> 0 directly
    router.reset()
    router.plan(fen_2q, ply=28)
    fen_0q = "r1b2rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1B2RK1 w - - 0 16"
    p_0q = router.plan(fen_0q, ply=30)
    assert "queens_traded" in p_0q.events
    assert "middlegame_attack" in p_0q.evicted_on_transition
    assert p_0q.active_branches == ["queenless_play", "tactics_forcing"]

    # Transition into opposite-colored bishops
    fen_ocb = "r4rk1/ppp1bppp/8/3p4/2BP4/5N2/PPP2PPP/R4RK1 w - - 0 19"
    p_ocb = router.plan(fen_ocb, ply=36)
    assert "opposite_bishops_detected" in p_ocb.events
    assert "opposite_bishops" in p_ocb.active_branches

    # Transition into endgame (piece_count <= 10)
    fen_eg = "3r2k1/p3b2p/8/8/8/3B4/P6P/4R1K1 w - - 0 23"
    p_eg = router.plan(fen_eg, ply=44)
    assert "entered_endgame" in p_eg.events
    assert "queenless_play" in p_eg.evicted_on_transition
    assert p_eg.active_branches == ["endgame_conversion", "opposite_bishops", "tactics_forcing"]


def test_assert_no_evicted_leak_passes_clean_and_catches_leaks() -> None:
    router = Router(SKILLS_DIR, BOOK_PATH)
    active_id = "queenless_play"
    evicted_id = "opening_principles"
    handoff = TypedHandoff(ply=30, phase="middlegame", last_move="d4d5", summary="x" * 350)
    assert len(handoff.summary) == SUMMARY_MAX_CHARS

    fen = "r1b2rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1B2RK1 w - - 0 16"
    legal_moves = extract_features(fen, ply=30).legal_moves_uci
    clean_msgs = build_isolated_frame(
        FIXED_PREFIX,
        router.skill_texts[active_id],
        fen,
        legal_moves,
        handoff,
    )

    evicted_skills = {evicted_id: router.skill_texts[evicted_id]}
    evicted_hashes = {evicted_id: router.skill_hashes[evicted_id]}

    # Clean frame passes.
    assert_no_evicted_leak(clean_msgs, evicted_skills, evicted_hashes)

    # Leaked skill ID fails.
    leaked_id_msgs = [
        clean_msgs[0],
        {"role": "user", "content": clean_msgs[1]["content"] + f"\nref: {evicted_id}"},
    ]
    with pytest.raises(EvictedSkillLeakError):
        assert_no_evicted_leak(leaked_id_msgs, evicted_skills, evicted_hashes)

    # Leaked skill hash fails.
    leaked_hash_msgs = [
        clean_msgs[0],
        {"role": "user", "content": clean_msgs[1]["content"] + f"\n{router.skill_hashes[evicted_id]}"},
    ]
    with pytest.raises(EvictedSkillLeakError):
        assert_no_evicted_leak(leaked_hash_msgs, evicted_skills, evicted_hashes)

    # Leaked distinctive line from evicted SKILL.md fails.
    evicted_line = next(
        line.strip()
        for line in router.skill_texts[evicted_id].splitlines()
        if len(line.strip()) >= 32
    )
    leaked_text_msgs = [
        clean_msgs[0],
        {"role": "user", "content": clean_msgs[1]["content"] + f"\n{evicted_line}"},
    ]
    with pytest.raises(EvictedSkillLeakError):
        assert_no_evicted_leak(leaked_text_msgs, evicted_skills, evicted_hashes)


def test_arbiter_decision_tree_all_branches_and_fallback() -> None:
    arbiter = Arbiter()
    fen = chess.Board().fen()

    # 1. Consensus
    res_cons = [
        _make_branch("opening_principles", "e2e4", 0.72),
        _make_branch("tactics_forcing", "e2e4", 0.65),
    ]
    d_cons = arbiter.decide(fen, res_cons)
    assert d_cons.reason == "consensus"
    assert d_cons.selected_move == "e2e4"
    assert d_cons.winner_branch == "opening_principles"
    assert d_cons.evicted_losing_branches == ["tactics_forcing"]

    # 2a. Priority rule via high-confidence tactics_forcing
    res_prio = [
        _make_branch("middlegame_attack", "d2d4", 0.78),
        _make_branch("tactics_forcing", "e2e4", 0.85),
    ]
    d_prio = arbiter.decide(fen, res_prio, in_check=False)
    assert d_prio.reason == "priority_rule"
    assert d_prio.selected_move == "e2e4"
    assert d_prio.winner_branch == "tactics_forcing"
    assert d_prio.evicted_losing_branches == ["middlegame_attack"]

    # 2b. Priority rule via in_check even when tactics confidence < 0.8
    res_chk = [
        _make_branch("middlegame_attack", "d2d4", 0.90),
        _make_branch("tactics_forcing", "e2e4", 0.55),
    ]
    d_chk = arbiter.decide(fen, res_chk, in_check=True)
    assert d_chk.reason == "priority_rule"
    assert d_chk.winner_branch == "tactics_forcing"

    # 3. Confidence gap >= 0.25
    res_gap = [
        _make_branch("queenless_play", "c2c4", 0.86),
        _make_branch("opposite_bishops", "g1f3", 0.55),
    ]
    d_gap = arbiter.decide(fen, res_gap)
    assert d_gap.reason == "confidence_gap"
    assert d_gap.selected_move == "c2c4"
    assert d_gap.winner_branch == "queenless_play"
    assert d_gap.evicted_losing_branches == ["opposite_bishops"]

    # 4. Escalation on close conflict, verifying compact handoffs omit SKILL.md / hashes
    captured: dict[str, Any] = {}

    def fake_escalate(esc_fen: str, compact_handoffs: list[dict[str, Any]]) -> dict[str, Any]:
        captured["fen"] = esc_fen
        captured["handoffs"] = compact_handoffs
        return {"move": "g1f3", "tokens_in": 60, "tokens_out": 20, "latency_ms": 2.0}

    res_esc = [
        _make_branch("queenless_play", "d2d4", 0.68, skill_hash="sha256:secret1"),
        _make_branch("opposite_bishops", "g1f3", 0.62, skill_hash="sha256:secret2"),
    ]
    d_esc = arbiter.decide(fen, res_esc, escalation_fn=fake_escalate)
    assert d_esc.reason == "escalation"
    assert d_esc.escalation_triggered is True
    assert d_esc.selected_move == "g1f3"
    assert d_esc.winner_branch == "opposite_bishops"
    assert d_esc.evicted_losing_branches == ["queenless_play"]
    serialized = json.dumps(captured["handoffs"])
    assert "sha256:secret" not in serialized
    assert "skill_hash" not in serialized

    # 5. Fallback when no valid legal moves are returned
    res_bad = [
        _make_branch("opening_principles", "e2e5", 0.99),  # illegal
        _make_branch("tactics_forcing", "z9z9", 0.99),     # illegal
    ]
    d_bad = arbiter.decide(fen, res_bad)
    assert d_bad.reason == "fallback"
    assert d_bad.fallback_used is True
    assert d_bad.selected_move in extract_features(fen).legal_moves_uci
    assert set(d_bad.evicted_losing_branches) == {"opening_principles", "tactics_forcing"}


def test_find_first_divergence() -> None:
    trace_a = [
        {"ply": 0, "position_id": "p0", "active_branches": [], "handoff_out": {"summary": "book"}, "selected_move": "e2e4"},
        {"ply": 5, "position_id": "p5", "active_branches": ["a", "b"], "handoff_out": {"summary": "ok"}, "selected_move": "g1f3"},
        {"ply": 8, "position_id": "p8", "active_branches": ["a", "c"], "handoff_out": {"summary": "x"}, "selected_move": "d2d4"},
    ]
    assert find_first_divergence(trace_a, list(trace_a)) is None

    trace_b = [
        dict(trace_a[0]),
        {"ply": 5, "position_id": "p5", "active_branches": ["a", "b"], "handoff_out": {"summary": "changed"}, "selected_move": "g1f3"},
        dict(trace_a[2]),
    ]
    div = find_first_divergence(trace_a, trace_b)
    assert div is not None
    assert div["ply"] == 5
    assert div["fields"] == ["handoff_out.summary"]


def test_dataset_skills_integrity_and_replay_delta(tmp_path: Path) -> None:
    skill_files = sorted(SKILLS_DIR.glob("*.SKILL.md"))
    assert len(skill_files) == 11
    for sf in skill_files:
        line_count = len(sf.read_text(encoding="utf-8").splitlines())
        assert 20 <= line_count <= 35, f"{sf.name} has {line_count} lines"

    positions = json.loads(POSITIONS_PATH.read_text(encoding="utf-8"))
    assert len(positions) >= 12
    for pos in positions:
        board = chess.Board(pos["fen"])
        assert board.is_valid(), f"Invalid FEN in {pos['id']}"
        if "ground_truth_best_uci" in pos:
            assert chess.Move.from_uci(pos["ground_truth_best_uci"]) in board.legal_moves

    trace_file = tmp_path / "dag_test.jsonl"
    runner = DAGRunner(router=Router(SKILLS_DIR, BOOK_PATH), client=MockLLMClient(), config=LLMConfig(mock=True))
    trace = runner.run_positions(positions, mode="dag", trace_path=trace_file)
    metrics = compute_metrics(trace, positions)
    assert metrics["router_error_rate"] == 0.0
    assert metrics["skill_failure_rate"] == 0.0
    assert metrics["book_hit_rate"] > 0.0

    # Isolated replay swaps a single skill and returns a clean delta dict.
    delta = replay_node(
        trace_path=trace_file,
        ply=24,
        skill_path=SKILLS_DIR / "queenless_play.SKILL.md",
        mock=True,
    )
    assert delta["ply"] == 24
    assert delta["skill_hash_before"] != delta["skill_hash_after"]
    assert delta["skill_hash_after"].startswith("sha256:")
    assert delta["legal_on_first_try_after"] is True
    assert delta["tokens_in_after"] > 0


def test_metrics_bucket_rating_and_token_efficiency() -> None:
    positions = [
        {"id": "p1", "ply": 10, "bucket": "endgame", "rating": 1600, "ground_truth_best_uci": "e2e4"},
        {"id": "p2", "ply": 20, "bucket": "endgame", "rating": 2050, "ground_truth_best_uci": "d2d4"},
        {"id": "p3", "ply": 30, "bucket": "middlegame_2q", "rating": 2300, "ground_truth_best_uci": "g1f3"},
    ]
    trace = [
        {
            "mode": "dag",
            "position_id": "p1",
            "ply": 10,
            "selected_move": "e2e4",
            "legal_on_first_try": True,
            "fallback_used": False,
            "tokens_in_total": 300,
            "tokens_out_total": 50,
            "peak_tokens_in_branch": 300,
            "wall_clock_ms": 10.0,
        },
        {
            "mode": "dag",
            "position_id": "p2",
            "ply": 20,
            "selected_move": "c2c4",
            "legal_on_first_try": True,
            "fallback_used": False,
            "tokens_in_total": 300,
            "tokens_out_total": 50,
            "peak_tokens_in_branch": 300,
            "wall_clock_ms": 12.0,
        },
        {
            "mode": "dag",
            "position_id": "p3",
            "ply": 30,
            "selected_move": "g1f3",
            "legal_on_first_try": True,
            "fallback_used": False,
            "tokens_in_total": 600,
            "tokens_out_total": 80,
            "peak_tokens_in_branch": 400,
            "wall_clock_ms": 14.0,
        },
    ]
    m = compute_metrics(trace, positions)
    assert m["puzzle_correct"] == 2
    assert m["puzzle_total"] == 3
    assert m["puzzle_accuracy"] == round(2 / 3, 4)
    assert m["tokens_per_correct_solve"] == 600.0
    assert m["fallback_rate"] == 0.0
    assert m["avg_tokens_out_total"] == 60.0
    assert m["accuracy_by_bucket"]["endgame"] == {"correct": 1, "total": 2, "rate": 0.5}
    assert m["accuracy_by_bucket"]["middlegame_2q"] == {"correct": 1, "total": 1, "rate": 1.0}
    assert m["accuracy_by_rating_band"]["<1800"]["rate"] == 1.0
    assert m["accuracy_by_rating_band"]["1800-2199"]["rate"] == 0.0
    assert m["accuracy_by_rating_band"]["2200+"]["rate"] == 1.0


def test_reeval_wrong_and_fallback_counting() -> None:
    from evals.reeval_wrong import find_failed_puzzles, summarize_reeval

    start_fen = chess.Board().fen()
    puzzles = [
        {"id": "lichess_a", "puzzle_id": "a", "ply": 0, "fen": start_fen, "ground_truth_best_uci": "e2e4"},
        {"id": "lichess_b", "puzzle_id": "b", "ply": 0, "fen": start_fen, "ground_truth_best_uci": "d2d4"},
        {"id": "lichess_c", "puzzle_id": "c", "ply": 0, "fen": start_fen, "ground_truth_best_uci": "g1f3"},
    ]
    pass1 = {
        "a": {"move": "e2e4"},          # correct
        "b": {"move": "c2c4"},          # wrong_move
        "c": {"move": "z9z9"},          # illegal_fallback
    }
    failed = find_failed_puzzles(puzzles, pass1)
    assert [f["puzzle_id"] for f in failed] == ["b", "c"]
    assert failed[0]["reason"] == "wrong_move"
    assert failed[1]["reason"] == "illegal_fallback"

    pass2 = {
        "b": {"move": "d2d4"},          # recovered!
        "c": {"move": "a2a3"},          # still wrong, but legal
    }
    s = summarize_reeval(puzzles, pass1, pass2, pass1_tokens_in=900, pass2_tokens_in=400, tier="neon_low")
    assert s["pass1_correct"] == 1
    assert s["pass1_fallback_count"] == 1
    assert s["reeval_attempted"] == 2
    assert s["reeval_recovered"] == 1
    assert s["pass2_fallback_count"] == 0
    assert s["final_correct"] == 2
    assert s["final_accuracy"] == round(2 / 3, 4)
    assert s["total_tokens_in_with_reeval"] == 1300
    assert s["tokens_per_final_solve"] == 650.0


def test_patterns_combo_graph_motifs_and_three_eval_modes() -> None:
    from evals.pipeline_eval import load_eval_modes, run_mode
    from src.patterns import (
        build_combination_graph,
        detect_endgame_patterns,
        detect_middlegame_patterns,
        format_stage_context,
        lookup_historical_motifs,
    )

    # Middlegame with forcing check/capture (00008-like)
    fen_mg = "r6k/pp2r2p/4Rp1Q/3p4/8/1N1P2b1/PqP3PP/7K w - - 0 25"
    mg = detect_middlegame_patterns(fen_mg)
    assert isinstance(mg["hanging_opponent_pieces"], list)
    assert isinstance(mg["open_files"], list)
    graph = build_combination_graph(fen_mg, max_branches=4)
    assert "verified_wins" in graph and "refuted_forcing" in graph
    motifs_mg = lookup_historical_motifs("middlegame", mg_patterns=mg, combo_graph=graph)
    assert len(motifs_mg) <= 2

    # Endgame with passed pawn and opposition
    fen_eg = "8/8/4k3/4P3/4K3/8/8/8 w - - 0 40"
    eg = detect_endgame_patterns(fen_eg)
    assert eg["direct_opposition"] is True
    assert any(p["square"] == "e5" for p in eg["passed_pawns"])
    motifs_eg = lookup_historical_motifs("endgame", eg_patterns=eg)
    assert any(m["id"] in ("king_opposition_key_squares", "passed_pawn_race") for m in motifs_eg)

    # Carbon review regressions: light queenless positions route as endgame with NO open_files motif
    router = Router(SKILLS_DIR, BOOK_PATH)
    hard_puzzles = json.loads((REPO_ROOT / "data" / "lichess_hard_puzzles.json").read_text(encoding="utf-8"))
    by_pid = {p["puzzle_id"]: p for p in hard_puzzles}
    for q_pid in ("004sY", "00A5m", "005qG"):
        router.reset()
        plan = router.plan(by_pid[q_pid]["fen"], by_pid[q_pid]["ply"])
        assert plan.phase == "endgame", f"{q_pid} should route as endgame, got {plan.phase}"
        mg_q = detect_middlegame_patterns(by_pid[q_pid]["fen"])
        assert mg_q["open_files"] == []
    # Quiet endgame positions skip tactics_forcing fan-out
    for quiet_pid in ("004sY", "00A5m"):
        router.reset()
        plan = router.plan(by_pid[quiet_pid]["fen"], by_pid[quiet_pid]["ply"])
        assert "tactics_forcing" not in plan.active_branches

    # Carbon review regressions: full-reply SEE/quiescence catches Qf5# on 004M1 & Qxd2/Nxd2 on 004sg
    g_m1 = build_combination_graph(by_pid["004M1"]["fen"])
    refuted_m1 = {n["move"]: n for n in g_m1["refuted_forcing"]}
    assert "g2b7" in refuted_m1 and refuted_m1["g2b7"]["swing"] <= -50.0  # Bxb7 allows Qf5#
    assert "f4g6" in refuted_m1  # Nxg6 refuted by Qf5+
    assert all(n["move"] != "f4g6" for n in g_m1["verified_wins"])

    g_sg = build_combination_graph(by_pid["004sg"]["fen"])
    assert g_sg["suppressed_material_swings"] is True  # e6 pawn at 2 steps triggers S3 promotion-race gate
    assert all(n["move"] not in ("b6c5", "d6c5") for n in g_sg["verified_wins"])

    g_55y = build_combination_graph(by_pid["0055Y"]["fen"])
    assert [n["move"] for n in g_55y["verified_wins"]] == ["f2e3"]  # fxe3 is sole verified win

    # 3 distinct per-stage modes produce strictly increasing context sizes on tactical middlegame
    modes = load_eval_modes(REPO_ROOT / "configs" / "eval_modes.json")
    assert list(modes.keys()) == ["economy_fast", "balanced_dag", "deep_tactical_graph"]

    ctx_econ = format_stage_context(by_pid["004M1"]["fen"], "middlegame", "tactics_forcing", modes["economy_fast"]["middlegame"])
    ctx_deep = format_stage_context(by_pid["004M1"]["fen"], "middlegame", "tactics_forcing", modes["deep_tactical_graph"]["middlegame"])
    assert len(ctx_deep) > len(ctx_econ)
    assert "tactical_sacrifice_warning" in ctx_deep
    assert "tactical_sacrifice_warning" not in ctx_econ

    # Smoke run all 3 modes in mock mode on 2 puzzles
    sample_puzzles = hard_puzzles[:2]
    r_econ = run_mode("economy_fast", modes["economy_fast"], sample_puzzles, mock=True, traces_dir="/tmp")
    r_deep = run_mode("deep_tactical_graph", modes["deep_tactical_graph"], sample_puzzles, mock=True, traces_dir="/tmp")
    assert r_deep["metrics"]["avg_tokens_in_total"] > r_econ["metrics"]["avg_tokens_in_total"]


def test_cascade_early_exit_gates_secondary_branches() -> None:
    from evals.pipeline_eval import load_eval_modes

    modes = load_eval_modes(REPO_ROOT / "configs" / "eval_modes.json")
    fen = "r1bq1rk1/2p1bppp/p2p1n2/np2p3/4P3/1BP2N1P/PP1P1PP1/RNBQR1K1 w - - 1 10"

    # Low threshold -> primary branch triggers early exit, skipping secondary branches
    cfg_exit = dict(modes["balanced_dag"])
    cfg_exit["cascade_early_exit"] = {"enabled": True, "confidence_threshold": 0.50}
    runner_exit = DAGRunner(
        router=Router(SKILLS_DIR, BOOK_PATH),
        client=MockLLMClient(),
        config=LLMConfig(mock=True),
        stage_configs=cfg_exit,
    )
    rec_exit, _ = runner_exit.run_dag_step(fen=fen, ply=18, move_history=[], position_id="cascade_hit")
    assert rec_exit["cascade_early_exit"] is True
    assert len(rec_exit["skipped_cascade_branches"]) >= 1
    assert len(rec_exit["branch_results"]) == 1

    # Impossible threshold -> fans out to all active branches
    cfg_full = dict(modes["balanced_dag"])
    cfg_full["cascade_early_exit"] = {"enabled": True, "confidence_threshold": 0.999}
    runner_full = DAGRunner(
        router=Router(SKILLS_DIR, BOOK_PATH),
        client=MockLLMClient(),
        config=LLMConfig(mock=True),
        stage_configs=cfg_full,
    )
    rec_full, _ = runner_full.run_dag_step(fen=fen, ply=18, move_history=[], position_id="cascade_miss")
    assert rec_full["cascade_early_exit"] is False
    assert rec_full["skipped_cascade_branches"] == []
    assert len(rec_full["branch_results"]) == len(rec_full["active_branches"])
    assert rec_exit["tokens_in_total"] < rec_full["tokens_in_total"]


def test_in_check_pins_tactics_forcing_under_max_branches() -> None:
    from evals.pipeline_eval import load_eval_modes

    modes = load_eval_modes(REPO_ROOT / "configs" / "eval_modes.json")
    fen_check = "3R2k1/5ppp/8/8/8/7P/5PP1/4q1K1 w - - 0 1"  # White king in check by Qe1+, Kh2 legal
    cfg = dict(modes["economy_fast"])
    cfg["cascade_early_exit"] = {"enabled": False}
    runner = DAGRunner(
        router=Router(SKILLS_DIR, BOOK_PATH),
        client=MockLLMClient(),
        config=LLMConfig(mock=True),
        stage_configs=cfg,
    )
    rec, _ = runner.run_dag_step(fen=fen_check, ply=30, move_history=[], position_id="in_check_pin")
    assert "tactics_forcing" in rec["active_branches"]
    assert len(rec["active_branches"]) <= 2


def test_arbiter_filters_refuted_moves() -> None:
    arbiter = Arbiter()
    fen = "r1bq1rk1/2p1bppp/p2p1n2/np2p3/4P3/1BP2N1P/PP1P1PP1/RNBQR1K1 w - - 1 10"
    res = [
        _make_branch("middlegame_attack", "b3f7", 0.95),
        _make_branch("tactics_forcing", "b3c2", 0.75),
    ]
    dec = arbiter.decide(fen, res, refuted_moves={"b3f7"})
    assert dec.selected_move == "b3c2"
    assert dec.winner_branch == "tactics_forcing"


def test_extract_json_recovers_truncated_move() -> None:
    from src.runner import _extract_json_object

    truncated = '{"move": "g3e4", "confidence": 0.88, "plan": "Capture central pawn and'
    parsed = _extract_json_object(truncated)
    assert parsed["move"] == "g3e4"
    assert parsed["confidence"] == 0.88








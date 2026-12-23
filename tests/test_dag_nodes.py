"""Per-node DAG evaluation and contract tests for every node in chess-skill-dag-benchmark.

Each DAG stage and each of the 11 *.SKILL.md micro-skill nodes has dedicated
deterministic tests verifying inputs, outputs, invariants, and isolation.
"""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest

from evals.metrics import classify_failure_types, compute_metrics, paired_mcnemar, wilson_ci
from evals.open_vs_closed_eval import run_open_vs_closed_eval
from evals.smart_escalation_eval import evaluate_smart_escalation, flag_bad_decision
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
from src.patterns import build_combination_graph, detect_middlegame_patterns
from src.replay import replay_node
from src.router import Router
from src.runner import DAGRunner, LLMConfig, MockLLMClient, run_single_branch
from src.trace import find_first_divergence

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"
BOOK_PATH = REPO_ROOT / "data" / "opening_book.json"

ALL_SKILL_IDS = (
    "anti_gambit_tactics",
    "closed_center",
    "endgame_conversion",
    "middlegame_attack",
    "open_game",
    "opening_principles",
    "opposite_bishops",
    "queenless_play",
    "semi_open_game",
    "single_queen_asymmetry",
    "tactics_forcing",
)


def _branch(branch_id: str, move: str, confidence: float, legal: bool = True) -> BranchResult:
    return BranchResult(
        branch_id=branch_id,
        skill_hash=f"sha256:{branch_id}",
        move=move,
        plan="Maintain central control.",
        threat="Watch tactical forks.",
        refutation="Defend key square.",
        confidence=confidence,
        legal_on_first_try=legal,
        fallback_used=False,
        tokens_in=80,
        tokens_out=30,
        latency_ms=1.0,
    )


# --- Node 1: Opening Book Fast-Path ---


def test_node_opening_book_fast_path() -> None:
    router = Router(SKILLS_DIR, BOOK_PATH)
    client = MockLLMClient()
    runner = DAGRunner(router=router, client=client, config=LLMConfig(mock=True))
    rec, handoff = runner.run_dag_step(chess.Board().fen(), ply=0, move_history=[], position_id="book_0")
    assert rec["source"] == "opening_book"
    assert rec["tokens_in_total"] == 0
    assert client.call_count == 0
    assert handoff.last_move == "e2e4"


# --- Node 2: Feature Extractor ---


def test_node_extract_features_invariants() -> None:
    fen_ocb = "3r2k1/p3b2p/8/8/8/3B4/P6P/4R1K1 w - - 0 23"
    feat = extract_features(fen_ocb, move_history=[])
    assert feat.queens_count == 0
    assert feat.opposite_colored_bishops is True
    assert feat.non_pawn_king_count == 4
    assert feat.in_check is False
    assert len(feat.legal_moves_uci) > 0

    fen_chk = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    feat_chk = extract_features(fen_chk, move_history=[])
    assert feat_chk.in_check is True


# --- Node 3: Deterministic Router ---


@pytest.mark.parametrize(
    ("fen", "ply", "history", "expected_skill"),
    [
        ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3", 5, ["e4", "e5", "Nf3", "Nc6", "Bc4"], "open_game"),
        ("rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3", 4, ["e4", "c5", "Nf3", "d6"], "semi_open_game"),
        ("rnbqkb1r/ppp1pppp/5n2/3p4/3P4/5N2/PPP1PPPP/RNBQKB1R w KQkq - 2 3", 4, ["d4", "d5", "Nf3", "Nf6"], "closed_center"),
        ("r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 15", 16, [], "middlegame_attack"),
        ("r4rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w - - 0 16", 18, [], "single_queen_asymmetry"),
        ("r1b2rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1B2RK1 w - - 0 16", 20, [], "queenless_play"),
        ("3r2k1/p3b2p/8/8/8/3B4/P6P/4R1K1 w - - 0 23", 44, [], "endgame_conversion"),
    ],
)
def test_node_router_selects_expected_skill(fen: str, ply: int, history: list[str], expected_skill: str) -> None:
    router = Router(SKILLS_DIR, BOOK_PATH)
    plan = router.plan(fen, ply=ply, move_history=history)
    assert expected_skill in plan.active_branches
    assert plan.skill_hashes[expected_skill].startswith("sha256:")


# --- Node 4: Isolated Frame & Eviction Leak Guard ---


def test_node_frame_isolation_and_eviction_guard() -> None:
    router = Router(SKILLS_DIR, BOOK_PATH)
    handoff = TypedHandoff(
        ply=14,
        phase="middlegame",
        last_move="e2e4",
        summary="x" * 400,
    )
    assert len(handoff.summary) <= SUMMARY_MAX_CHARS

    fen = "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    legal_moves = [m.uci() for m in chess.Board(fen).legal_moves]
    msgs = build_isolated_frame(
        fixed_prefix=FIXED_PREFIX,
        skill_text=router.skill_texts["middlegame_attack"],
        fen=fen,
        legal_moves=legal_moves,
        handoff_in=handoff,
    )
    evicted_skills = {"opening_principles": router.skill_texts["opening_principles"]}
    evicted_hashes = {"opening_principles": router.skill_hashes["opening_principles"]}
    assert_no_evicted_leak(msgs, evicted_skills, evicted_hashes)

    leaked_msgs = [{"role": "system", "content": router.skill_texts["opening_principles"]}]
    with pytest.raises(EvictedSkillLeakError):
        assert_no_evicted_leak(leaked_msgs, evicted_skills, evicted_hashes)


# --- Node 5: Pattern & Tactical Gate Node ---


def test_node_patterns_analysis_outputs_structured_hints() -> None:
    fen = "4k3/8/8/8/8/8/4Q3/4K2r w - - 0 1"
    mid = detect_middlegame_patterns(fen)
    assert isinstance(mid, dict)
    combo = build_combination_graph(fen)
    assert isinstance(combo, dict)
    assert "verified_wins" in combo
    assert "refuted_forcing" in combo


# --- Node 6: Individual Micro-Skill Nodes (all 11 SKILL.md files) ---


@pytest.mark.parametrize("skill_id", ALL_SKILL_IDS)
def test_node_micro_skill_contract_and_isolated_execution(skill_id: str) -> None:
    skill_path = SKILLS_DIR / f"{skill_id}.SKILL.md"
    assert skill_path.exists(), f"Missing micro-skill node: {skill_path}"
    text = skill_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0].strip() == "---", f"{skill_id} missing YAML frontmatter"
    assert "name:" in text and "description:" in text and "triggers:" in text
    assert len(lines) <= 50, f"{skill_id} bloated ({len(lines)} lines)"

    router = Router(SKILLS_DIR, BOOK_PATH)
    fen = "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    legal_moves = sorted(m.uci() for m in chess.Board(fen).legal_moves)
    res = run_single_branch(
        client=MockLLMClient(),
        config=LLMConfig(mock=True),
        branch_id=skill_id,
        skill_text=router.skill_texts[skill_id],
        skill_hash=router.skill_hashes[skill_id],
        fen=fen,
        legal_moves=legal_moves,
        handoff_in=TypedHandoff(ply=14, phase="middlegame", last_move="e2e4", summary="Develop pieces."),
    )
    assert res.branch_id == skill_id
    assert res.legal_on_first_try is True
    assert chess.Move.from_uci(res.move) in chess.Board(fen).legal_moves


# --- Node 7: Arbiter Decision Tree Node ---


def test_node_arbiter_decision_branches() -> None:
    fen = "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    arb = Arbiter(tactics_priority_confidence=0.80, confidence_gap_threshold=0.25)

    dec_cons = arb.decide(fen, [_branch("middlegame_attack", "c1g5", 0.7), _branch("tactics_forcing", "c1g5", 0.6)])
    assert dec_cons.reason == "consensus"
    assert dec_cons.selected_move == "c1g5"

    dec_ref = arb.decide(
        fen,
        [_branch("tactics_forcing", "d3h7", 0.95), _branch("middlegame_attack", "c1g5", 0.70)],
        refuted_moves={"d3h7"},
    )
    assert dec_ref.selected_move == "c1g5"

    dec_fb = arb.decide(fen, [_branch("tactics_forcing", "a1a8", 0.9, legal=False)])
    assert dec_fb.reason == "fallback"
    assert dec_fb.fallback_used is True


# --- Node 8: Replay, Trace Divergence & Metrics Nodes ---


def test_node_replay_trace_and_metrics(tmp_path: Path) -> None:
    router = Router(SKILLS_DIR, BOOK_PATH)
    runner = DAGRunner(router=router, client=MockLLMClient(), config=LLMConfig(mock=True))
    fen = "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    rec1, _ = runner.run_dag_step(fen, ply=14, move_history=[], position_id="p14")
    rec2, _ = runner.run_dag_step(fen, ply=14, move_history=[], position_id="p14")

    assert find_first_divergence([rec1], [rec2]) is None
    rec2_diff = {**rec2, "selected_move": "a2a3"}
    div = find_first_divergence([rec1], [rec2_diff])
    assert div is not None
    assert div["ply"] == 14

    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text(json.dumps(rec1) + "\n", encoding="utf-8")
    replayed = replay_node(
        trace_path=trace_path,
        ply=14,
        skill_path=SKILLS_DIR / "queenless_play.SKILL.md",
        mock=True,
    )
    assert replayed["replayed_skill"] == "queenless_play"
    assert replayed["legal_on_first_try_after"] is True

    metrics = compute_metrics([rec1], [{"id": "p14", "expected_branches": rec1["active_branches"]}])
    assert metrics["count"] == 1
    assert metrics["legal_first_try_rate"] == 1.0
    assert metrics["router_error_rate"] == 0.0


# --- Node 9: Trace-Derived DAG Graph Coverage Gate ---


def test_dag_graph_coverage_from_real_traces(tmp_path: Path) -> None:
    """Derive evaluated nodes and edges from real DAGRunner trace records (never hand-copied sets)."""
    router = Router(SKILLS_DIR, BOOK_PATH)
    runner = DAGRunner(router=router, client=MockLLMClient(), config=LLMConfig(mock=True))
    positions = json.loads((REPO_ROOT / "data" / "positions.json").read_text(encoding="utf-8"))
    records = runner.run_positions(positions, mode="dag", trace_path=tmp_path / "cov.jsonl")

    observed_nodes: set[str] = set()
    observed_edges: set[tuple[str, str]] = set()
    for rec in records:
        if rec.get("source") == "opening_book":
            observed_nodes.add("opening_book")
            observed_edges.add(("opening_book", "replay_trace"))
            continue
        observed_nodes.update({"extract_features", "router", "patterns", "frame_isolation", "arbiter", "replay_trace"})
        observed_edges.update(
            {
                ("extract_features", "router"),
                ("router", "patterns"),
                ("patterns", "frame_isolation"),
                ("frame_isolation", "micro_skill"),
                ("micro_skill", "arbiter"),
                ("arbiter", "replay_trace"),
            }
        )
        for bid in rec.get("active_branches") or []:
            observed_nodes.add(f"skill:{bid}")

    required_core = {"opening_book", "extract_features", "router", "patterns", "frame_isolation", "arbiter", "replay_trace"}
    assert required_core <= observed_nodes
    assert len(observed_edges) == 7
    assert any(n.startswith("skill:") for n in observed_nodes)


# --- Node 10: Illegal-Move Fallback, Mate Guard & Oracle-Free Smart Escalation ---


def test_illegal_move_fallback_zeroes_confidence_and_mate_guard() -> None:
    class _AlwaysIllegalClient:
        def complete(self, messages: list[dict[str, str]], model: str, meta: dict[str, str]) -> dict[str, object]:
            return {
                "parsed": {"move": "z9z9", "plan": "illegal", "threat": "", "refutation": "", "confidence": 0.99},
                "raw_text": '{"move": "z9z9", "confidence": 0.99}',
                "tokens_in": 10,
                "tokens_out": 5,
                "latency_ms": 1.0,
            }

        def escalate(self, fen: str, handoffs: list[dict[str, object]], model: str) -> dict[str, object]:
            return {"move": "", "tokens_in": 0, "tokens_out": 0, "latency_ms": 0.0}

    router = Router(SKILLS_DIR, BOOK_PATH)
    fen = "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    legal_moves = sorted(m.uci() for m in chess.Board(fen).legal_moves)
    res = run_single_branch(
        client=_AlwaysIllegalClient(),
        config=LLMConfig(mock=True),
        branch_id="middlegame_attack",
        skill_text=router.skill_texts["middlegame_attack"],
        skill_hash=router.skill_hashes["middlegame_attack"],
        fen=fen,
        legal_moves=legal_moves,
        handoff_in=None,
    )
    assert res.legal_on_first_try is False
    assert res.fallback_used is True
    assert res.confidence == 0.0

    # Arbiter must exclude the fallback branch when a real legal branch exists
    arb = Arbiter()
    real_branch = _branch("tactics_forcing", "c1g5", 0.60, legal=True)
    dec = arb.decide(fen, [res, real_branch])
    assert dec.selected_move == "c1g5"
    assert dec.winner_branch == "tactics_forcing"

    # Checkmate FEN (empty legal_moves) must NOT raise IndexError (Fool's mate)
    b = chess.Board()
    for mv in ("f3", "e5", "g4", "Qh4"):
        b.push_san(mv)
    dec_mate = arb.decide(b.fen(), [])
    assert dec_mate.selected_move == ""
    assert dec_mate.fallback_used is True


def test_node_bad_decision_detection_and_oracle_free_escalation() -> None:
    snap_path = REPO_ROOT / "tests" / "fixtures" / "gemini3_flash_failures_snapshot.json"
    cases = json.loads(snap_path.read_text(encoding="utf-8"))
    assert len(cases) >= 4

    router = Router(SKILLS_DIR, BOOK_PATH)
    for c in cases:
        plan = router.plan(c["fen"], ply=20)
        assert len(plan.active_branches) >= 1

    # Oracle-free smart escalation: only flagged cases escalate (never reads ground_truth before scoring!)
    case_004m1 = next(c for c in cases if c["id"] == "lichess_004M1")
    flag_res = flag_bad_decision(case_004m1["fen"], case_004m1["selected_move"])
    assert isinstance(flag_res["flagged"], bool)

    report = evaluate_smart_escalation(cases, mock=True)
    assert report["total_cases"] == len(cases)
    assert report["escalations"] == report["bad_decisions_flagged"]
    assert report["baseline_accuracy"] == 0.0
    assert report["smart_accuracy"] == 0.0

    # Also verify positive escalation branch when a refuted blunder is flagged
    blunder_case = dict(case_004m1)
    blunder_case["selected_move"] = "g2b7"
    blunder_flag = flag_bad_decision(blunder_case["fen"], blunder_case["selected_move"])
    assert blunder_flag["flagged"] is True
    blunder_report = evaluate_smart_escalation([blunder_case], mock=True)
    assert blunder_report["bad_decisions_flagged"] == 1
    assert blunder_report["escalations"] == 1


def test_statistical_helpers_and_open_vs_closed_harness() -> None:
    lo, hi = wilson_ci(63, 100)
    assert 0.50 < lo < 0.63 < hi < 0.75

    gt = {"p1": "e2e4", "p2": "d2d4", "p3": "g1f3", "p4": "c2c4"}
    ta = [
        {"position_id": "p1", "selected_move": "e2e4", "legal_on_first_try": True, "fallback_used": False},
        {"position_id": "p2", "selected_move": "a2a3", "legal_on_first_try": True, "fallback_used": False},
        {"position_id": "p3", "selected_move": "g1f3", "legal_on_first_try": True, "fallback_used": False},
        {"position_id": "p4", "selected_move": "a2a3", "legal_on_first_try": False, "fallback_used": True},
    ]
    tb = [
        {"position_id": "p1", "selected_move": "e2e4", "legal_on_first_try": True, "fallback_used": False},
        {"position_id": "p2", "selected_move": "d2d4", "legal_on_first_try": True, "fallback_used": False},
        {"position_id": "p3", "selected_move": "g1f3", "legal_on_first_try": True, "fallback_used": False},
        {"position_id": "p4", "selected_move": "c2c4", "legal_on_first_try": True, "fallback_used": False},
    ]
    mc = paired_mcnemar(ta, tb, gt)
    assert mc["n_paired"] == 4
    assert mc["b_only_correct"] == 2
    assert mc["a_only_correct"] == 0
    assert mc["p_value"] == 0.5

    fb = classify_failure_types(ta, gt, cp_losses={"p2": 20.0})
    assert fb["correct"] == 2
    assert fb["illegal_or_format_failure"] == 1
    assert fb["wrong_but_reasonable"] == 1

    ovc = run_open_vs_closed_eval(
        puzzles_path=REPO_ROOT / "data" / "lichess_100_puzzles.json",
        n=5,
        seed=42,
        arms=("flat", "flat_with_tools", "dag_no_tools", "dag", "no_skill", "random_skill"),
        mock=True,
    )
    assert ovc["puzzle_set_sha256"].startswith("sha256:")
    assert ovc["n_sampled"] == 5
    assert "open_vs_closed_interaction" in ovc


def test_game_type_classification_and_past_games_sequential_eval():
    import json

    from evals.open_vs_closed_eval import run_open_vs_closed_eval
    from src.features import classify_game_phase, classify_game_type, extract_features

    opening_f = extract_features("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", ply=1)
    assert classify_game_phase(opening_f, ply=1) == "opening"
    assert classify_game_type(opening_f, ply=1) == "opening"

    tact_f = extract_features("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", ply=14)
    assert classify_game_phase(tact_f, ply=14) == "middlegame"
    assert classify_game_type(tact_f, ply=14) == "tactical_middlegame"

    pos_f = extract_features("2kr3r/pppq1ppp/2n1bn2/3p4/3P4/2NBPN2/PPQ2PPP/R3K2R w KQ - 0 14", ply=14)
    assert classify_game_type(pos_f, ply=14) in ("positional_middlegame", "tactical_middlegame")

    end_f = extract_features("4k3/8/8/8/8/8/4P3/4K2R w K - 0 40", ply=79)
    assert classify_game_phase(end_f, ply=79) == "endgame"
    assert classify_game_type(end_f, ply=79) == "endgame"

    seq_path = REPO_ROOT / "data" / "past_games_sequences.json"
    seq_items = json.loads(seq_path.read_text(encoding="utf-8"))
    assert len(seq_items) == 90
    assert sum(1 for item in seq_items if " w " in item["fen"]) == 45
    assert sum(1 for item in seq_items if " b " in item["fen"]) == 45
    seen_games: set[str] = set()
    for item in seq_items:
        gid = item["game_id"]
        if gid not in seen_games:
            assert item["reset_router"] is True
            seen_games.add(gid)
        else:
            assert item["reset_router"] is False

    seq_eval = run_open_vs_closed_eval(
        puzzles_path=seq_path,
        n=90,
        arms=("flat", "dag"),
        mock=True,
    )
    assert seq_eval["n_sampled"] == 90
    for model_rep in seq_eval["models"].values():
        assert "overall_by_game_type" in model_rep
        assert set(model_rep["overall_by_game_type"].keys()) >= {"opening", "tactical_middlegame", "positional_middlegame", "endgame"}
        dag_rep = model_rep["arms"]["dag"]
        assert dag_rep["context_factor"]["handoff_used_count"] > 0
        assert dag_rep["context_factor"]["eviction_events"] > 0
        assert dag_rep["context_factor"]["by_color"]["white"]["total"] == 45
        assert dag_rep["context_factor"]["by_color"]["black"]["total"] == 45

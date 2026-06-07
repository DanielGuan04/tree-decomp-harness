"""Tests for GameState (serialisation, budget guards, sub-agent vs top-level)."""
from __future__ import annotations

import tempfile
from pathlib import Path

from decomp_harness.state import (
    GameState, IterationRecord, SUBAGENT_MAX_NONCOMMIT_MOVES,
    MAX_NONCOMMIT_MOVES, is_subagent_tid,
)


def _fresh(tid="CCO-X", session_id="A"):
    tmp = tempfile.mkdtemp(prefix="decomp_test_")
    return GameState.fresh(tid=tid, session_id=session_id,
                           parent_spec="root spec",
                           workspace_root=str(Path(tmp) / "ws"))


def test_fresh_state_has_root_node_and_no_history():
    s = _fresh()
    assert s.tree.size == 1
    assert s.tree.root.spec == "root spec"
    assert s.moves_used == 0
    assert s.total_iterations == 0
    assert s.committed is False


def test_top_level_vs_subagent_budgets_differ():
    top = _fresh(tid="CCO-X")
    sub = _fresh(tid="CCO-X__sub_1__v0")
    assert top.max_noncommit_moves == MAX_NONCOMMIT_MOVES
    assert sub.max_noncommit_moves == SUBAGENT_MAX_NONCOMMIT_MOVES
    assert is_subagent_tid(sub.tid) and not is_subagent_tid(top.tid)
    assert sub.is_subagent and not top.is_subagent


def test_can_continue_flips_when_committed():
    s = _fresh()
    assert s.can_continue
    s.committed = True
    assert not s.can_continue
    assert s.termination_reason == "committed"


def test_termination_reason_reports_budget_exhaustion():
    s = _fresh()
    s.moves_used = s.max_noncommit_moves
    assert not s.can_continue
    assert s.termination_reason == "noncommit_moves_exhausted"


def test_serialise_roundtrip_preserves_fields():
    s = _fresh()
    s.moves_used = 3
    s.total_iterations = 5
    s.qwen_attempts = 32
    s.qwen_leakage_attempts = 32
    s.iterations.append(IterationRecord(
        iteration_idx=1, iteration_kind="add_nodes", accepted=True,
    ))
    blob = s.to_dict()
    s2 = GameState.from_dict(blob)
    assert s2.tid == s.tid
    assert s2.moves_used == 3
    assert s2.total_iterations == 5
    assert s2.qwen_attempts == 32
    assert s2.qwen_leakage_attempts == 32
    assert len(s2.iterations) == 1
    assert s2.iterations[0].iteration_kind == "add_nodes"


def test_remaining_counters():
    s = _fresh()
    s.moves_used = 4
    s.total_iterations = 10
    assert s.remaining_moves == s.max_noncommit_moves - 4
    assert s.remaining_iterations == s.max_total_iterations - 10

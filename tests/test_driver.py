"""Smoke tests for the session driver + agent abstraction."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from decomp_harness.agent import ScriptedAgent
from decomp_harness.clients import a10 as a10_client
from decomp_harness.driver import run_session


class _NoOpA10Backend:
    """In-test A10 backend that returns no consensus tests without making
    any LLM or sandbox calls. Replaces the driver's auto-installed
    MultiModelA10Backend so tests don't hit the local Bedrock gateway."""

    def run(self, spec, out_dir, time_limit=20.0, retry_threshold=5):
        return {"ok": False, "n_consensus_tests": 0,
                "active_models": [], "excluded_models": [],
                "rerun_used": False,
                "error": "no-op test backend",
                "elapsed_s": 0.0}


@pytest.fixture(autouse=True)
def _isolate_a10_backend():
    """Reset the module-level A10 backend before each test so prior tests
    can't leak a slow real backend into a later test."""
    saved = a10_client._backend
    a10_client._backend = _NoOpA10Backend()
    yield
    a10_client._backend = saved


COMMIT_NOW = '```json\n{"action": "commit"}\n```'


def _add_one_sub() -> str:
    return (
        '```json\n'
        '{"action": "add_nodes", "parent_id": "root", '
        '"children": [{"spec": "Atomic helper sub-problem with a one-line task."}]}'
        '\n```'
    )


def test_scripted_agent_returns_turns_in_order():
    agent = ScriptedAgent(turns=["a", "b", "c"])
    assert agent.respond("sys", []) == "a"
    assert agent.respond("sys", []) == "b"
    assert agent.respond("sys", []) == "c"


def test_scripted_agent_exhausts_with_stopiteration():
    agent = ScriptedAgent(turns=["only one"])
    agent.respond("sys", [])
    with pytest.raises(StopIteration):
        agent.respond("sys", [])


def test_run_session_runs_first_move_and_records_state(tmp_path):
    """The driver should accept the agent's first move, mutate the tree,
    and continue until budget exhaustion (here, until the ScriptedAgent
    runs out of turns and StopIteration propagates)."""
    agent = ScriptedAgent(turns=[_add_one_sub()])
    with pytest.raises(StopIteration):
        # Second turn has no scripted reply; driver loops because the
        # gate-1 verdict on the new sub will fail (no A10 backend), which
        # blocks neither the add nor any future move.
        run_session(
            tid="DRIVER-TEST",
            parent_spec="Solve a parent problem.",
            agent=agent,
            session_id="A",
            base=tmp_path,
        )

    # Confirm the session and the move actually landed on disk.
    state_path = tmp_path / "DRIVER-TEST" / "session_A" / "state.json"
    assert state_path.exists()
    moves_log = tmp_path / "DRIVER-TEST" / "session_A" / "moves.jsonl"
    assert moves_log.exists()
    assert moves_log.read_text().strip().splitlines()  # at least one record


def test_run_session_returns_committed_when_commit_succeeds(tmp_path, monkeypatch):
    """Stub evaluate_commit to always succeed and confirm the driver
    returns the bank tuple."""
    from decomp_harness import driver as driver_mod

    def fake_emit_move(state, raw):
        # Pretend the agent issued a commit that passed.
        return {
            "committed": True,
            "tuple": {"tid": state.tid, "n_nodes": state.tree.size,
                      "solutions": {}, "tree": state.tree.to_dict()},
        }

    monkeypatch.setattr(driver_mod, "emit_move", fake_emit_move)

    agent = ScriptedAgent(turns=[COMMIT_NOW])
    result = run_session(
        tid="COMMIT-OK",
        parent_spec="A parent spec.",
        agent=agent,
        session_id="A",
        base=tmp_path,
    )
    assert result["committed"] is True
    assert result["tuple"]["tid"] == "COMMIT-OK"

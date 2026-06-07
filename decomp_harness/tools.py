"""
Agent-facing tools.

These are the callable surface the Opus agent uses to inspect the current
state and emit moves. The agent calls them through the Claude Agent SDK
tool-use mechanism; each tool reads and (in the case of :func:`emit_move`)
mutates the session's :class:`GameState`.

Two design notes worth flagging up front:

* All mutations go through :func:`emit_move`. The agent emits a JSON move,
  the harness parses it, applies it to the tree, and re-evaluates the
  affected subtree under the session lock. There is no other write path.
* Session state lives on disk under :class:`Workspace`. ``state.json`` is
  written atomically after every move so a runner that crashes mid-session
  can be resumed without data loss.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import MAX_TREE_SIZE
from .evaluator import evaluate_commit, evaluate_locally_at, run_per_sub_validity
from .moves import (
    AddMove, CommitMove, DelegateMove, DeleteMove, EditMove,
    MoveParseError, MoveSemanticError, parse_move,
)
from .state import GameState, IterationRecord
from .tree import ROOT_ID, spec_hash
from .workspace import Workspace


log = logging.getLogger("decomp_harness.tools")


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------
def init_session(tid: str, session_id: str, parent_spec: str,
                 base: Optional[Path] = None) -> GameState:
    """Create a fresh session on disk and return its :class:`GameState`."""
    ws = Workspace.for_session(tid, session_id, base=base)
    ws.ensure_dirs()
    state = GameState.fresh(tid=tid, session_id=session_id,
                            parent_spec=parent_spec,
                            workspace_root=str(ws.root))
    state.save()
    return state


def load_session(tid: str, session_id: str,
                 base: Optional[Path] = None) -> GameState:
    """Load a previously-saved session."""
    ws = Workspace.for_session(tid, session_id, base=base)
    return GameState.from_dict(json.loads(ws.state_json.read_text()))


# ---------------------------------------------------------------------------
# Inspection tools (read-only)
# ---------------------------------------------------------------------------
def get_tree(state: GameState) -> Dict[str, Any]:
    """Return the current tree as a serialisable dict (node-id keyed)."""
    return state.tree.to_dict()


def get_parent_spec(state: GameState) -> str:
    """Return the root spec for the session."""
    return state.parent_spec


def get_move_history(state: GameState, last_n: int = 5) -> List[Dict]:
    """Return the last ``last_n`` Opus turns as dicts."""
    return [asdict(it) for it in state.iterations[-last_n:]]


def get_eval_report(state: GameState, move_idx: Optional[int] = None) -> Dict:
    """Return the structured eval report for ``move_idx`` (latest if omitted).

    The report is the one written by :func:`evaluate_locally_at`. It contains
    the affected parent's child verdicts (``v_qc``) and the parent's compose
    pass-count + failure mode.
    """
    if move_idx is None:
        move_idx = state.moves_used
    report_path = state.workspace.eval_report_json(move_idx)
    if not report_path.exists():
        return {"error": f"no eval report at move_{move_idx:03d}"}
    return json.loads(report_path.read_text())


def get_session_metrics(state: GameState) -> Dict[str, Any]:
    """Return cost + iteration counters for the current session."""
    return {
        "moves_used": state.moves_used,
        "total_iterations": state.total_iterations,
        "commit_attempts": state.commit_attempts,
        "committed": state.committed,
        "opus_calls": state.opus_calls,
        "a10_calls": state.a10_calls,
        "qwen_attempts": state.qwen_attempts,
        "qwen_leakage_attempts": state.qwen_leakage_attempts,
        "dollars_so_far": state.dollars_so_far,
    }


def list_deleted_subtrees(state: GameState) -> List[Dict]:
    """Browse archived subtrees. Each is restorable by ``add_nodes`` with the
    same spec."""
    return [
        {
            "archive_id": a.archive_id,
            "deleted_at_iteration": a.deleted_at_iteration,
            "root_spec_preview": a.root_spec[:200],
            "subtree_size": len(a.tree_snapshot),
        }
        for a in state.cache.deleted_archive.values()
    ]


# ---------------------------------------------------------------------------
# emit_move — the single mutation entry point
# ---------------------------------------------------------------------------
def emit_move(state: GameState, raw_response: str) -> Dict[str, Any]:
    """Parse one Opus response, apply the move, and re-evaluate the affected
    subtree. Returns a dict describing the move outcome.

    Outcomes:

    * ``{"accepted": True, "move_idx": N, "eval_report": {...}}``
    * ``{"accepted": False, "rejected_reason": "malformed", ...}``
    * ``{"accepted": False, "rejected_reason": "semantic", "error": "..."}``
    * ``{"accepted": False, "rejected_reason": "commit_failed", "blockers": [...]}``
    * ``{"committed": True, "tuple": {...}}`` if commit succeeded
    """
    with state.workspace.session_lock():
        return _emit_move_locked(state, raw_response)


def _emit_move_locked(state: GameState, raw_response: str) -> Dict[str, Any]:
    state.total_iterations += 1

    if not state.can_continue:
        return {"accepted": False, "rejected_reason": "session_terminated",
                "reason": state.termination_reason}

    # Parse the move.
    try:
        move = parse_move(raw_response, state.tree, max_tree_size=MAX_TREE_SIZE)
    except MoveParseError as e:
        return _handle_malformed(state, raw_response, str(e))
    except MoveSemanticError as e:
        return _handle_semantic_error(state, raw_response, str(e))

    state.pending_parser_retry = False

    if isinstance(move, CommitMove):
        return _apply_commit(state, raw_response)

    state.commit_blocked_until_next_move = False
    return _apply_non_commit(state, move, raw_response)


# ---------------------------------------------------------------------------
# Move handlers
# ---------------------------------------------------------------------------
def _handle_malformed(state: GameState, raw_response: str,
                      error_msg: str) -> Dict[str, Any]:
    if not state.pending_parser_retry:
        state.pending_parser_retry = True
        state.log_iteration(IterationRecord(
            iteration_idx=state.total_iterations,
            iteration_kind="parse_fail",
            raw_response=raw_response,
            parse_error=error_msg,
            accepted=False,
            rejected_reason="malformed",
        ))
        state.save()
        return {"accepted": False, "rejected_reason": "malformed",
                "error": error_msg, "retry_granted": True}
    # Second consecutive malformed: burn a move.
    state.moves_used += 1
    state.pending_parser_retry = False
    state.log_iteration(IterationRecord(
        iteration_idx=state.total_iterations,
        iteration_kind="parse_fail",
        move_idx=state.moves_used,
        raw_response=raw_response,
        parse_error=error_msg,
        accepted=False,
        rejected_reason="malformed_after_retry",
    ))
    state.save()
    return {"accepted": False, "rejected_reason": "malformed_after_retry",
            "error": error_msg, "moves_used": state.moves_used}


def _handle_semantic_error(state: GameState, raw_response: str,
                           error_msg: str) -> Dict[str, Any]:
    state.log_iteration(IterationRecord(
        iteration_idx=state.total_iterations,
        iteration_kind="parse_fail",
        raw_response=raw_response,
        semantic_error=error_msg,
        accepted=False,
        rejected_reason="semantic",
    ))
    state.save()
    return {"accepted": False, "rejected_reason": "semantic", "error": error_msg}


def _apply_non_commit(state: GameState, move: Any,
                      raw_response: str) -> Dict[str, Any]:
    state.moves_used += 1
    move_idx = state.moves_used
    kind = _move_kind(move)
    parsed_payload = _serialise_move(move)

    if isinstance(move, AddMove):
        target_parent_id = move.parent_id
        _apply_add(state, move)
    elif isinstance(move, EditMove):
        target_parent_id = move.parent_id
        _apply_edit(state, move)
    elif isinstance(move, DeleteMove):
        target_parent_id = move.parent_id
        _apply_delete(state, move, move_idx)
    elif isinstance(move, DelegateMove):
        target_parent_id = move.parent_id
        _apply_delegate(state, move)
    else:
        raise TypeError(f"unsupported move type: {type(move).__name__}")

    # Skip post-move re-eval on delegate: the gates are evaluated when the
    # sub-session merges its subtree back in. Running compose at a node that
    # is about to be replaced wastes spec-class-solver calls.
    if isinstance(move, DelegateMove):
        eval_report = {"deferred": "delegate spawns sub-session"}
    else:
        state.cache.rename_caches(state.tree.last_renames)
        eval_report = evaluate_locally_at(state, target_parent_id, move_idx)
        state.workspace.write_json(state.workspace.eval_report_json(move_idx), eval_report)

    state.reset_errors_since_last_move()
    state.log_iteration(IterationRecord(
        iteration_idx=state.total_iterations,
        iteration_kind=kind,
        move_idx=move_idx,
        raw_response=raw_response,
        parsed=parsed_payload,
        target_parent_id=target_parent_id,
        accepted=True,
    ))
    state.save()
    return {
        "accepted": True,
        "move_idx": move_idx,
        "kind": kind,
        "parsed": parsed_payload,
        "eval_report": eval_report,
    }


def _apply_commit(state: GameState, raw_response: str) -> Dict[str, Any]:
    if state.commit_blocked_until_next_move:
        return {"accepted": False, "rejected_reason": "commit_blocked",
                "error": "must emit one non-commit move between commit attempts"}

    state.commit_attempts += 1
    result = evaluate_commit(state, state.commit_attempts)
    state.commit_blocked_until_next_move = True

    record = IterationRecord(
        iteration_idx=state.total_iterations,
        iteration_kind="commit",
        commit_idx=state.commit_attempts,
        raw_response=raw_response,
        accepted=False,
        rejected_reason=None if result["committed"] else "commit_failed",
        commit_blockers=result.get("blockers"),
    )

    if result["committed"]:
        record.accepted = True
        state.committed = True
        state.committed_tuple = _build_tuple(state, result)
        state.log_iteration(record)
        state.save()
        return {"committed": True, "tuple": state.committed_tuple}

    state.log_iteration(record)
    state.save()
    return {"accepted": False, "rejected_reason": "commit_failed",
            "blockers": result["blockers"]}


# ---------------------------------------------------------------------------
# Per-move-type application
# ---------------------------------------------------------------------------
def _apply_add(state: GameState, move: AddMove) -> None:
    triples = [(pos, spec, code) for (pos, spec, code) in move.children]
    state.tree.add_children(move.parent_id, triples, iteration=state.total_iterations)


def _apply_edit(state: GameState, move: EditMove) -> None:
    for child_id, new_spec in move.edits.items():
        state.tree.edit_node_spec(child_id, new_spec, iteration=state.total_iterations)
        # Mark stale below the edited child so the agent sees what changed.
        state.cache.set_decomp_stale_on_subtree(state.tree, child_id)


def _apply_delete(state: GameState, move: DeleteMove, move_idx: int) -> None:
    for child_id in move.node_ids:
        archive_id = f"move_{move_idx:03d}__{child_id}"
        state.cache.archive_subtree(state.tree, child_id, archive_id,
                                    deleted_at_iteration=state.total_iterations)
    state.tree.delete_children(move.parent_id, list(move.node_ids))


def _apply_delegate(state: GameState, move: DelegateMove) -> None:
    """Record the intent for the driver. The actual sub-agent spawn happens
    in :func:`decomp_harness.driver._handle_delegate` after :func:`emit_move`
    returns — the driver reads the parsed move off ``state.iterations[-1]``
    and runs a parent-blind sub-session whose committed subtree replaces
    the child's subtree on merge. This hook only logs."""
    log.info(f"delegate_subtree requested on {move.child_id} (under {move.parent_id})")


# ---------------------------------------------------------------------------
# Bookkeeping helpers
# ---------------------------------------------------------------------------
def _move_kind(move: Any) -> str:
    if isinstance(move, AddMove): return "add_nodes"
    if isinstance(move, EditMove): return "edit_nodes"
    if isinstance(move, DeleteMove): return "delete_nodes"
    if isinstance(move, DelegateMove): return "delegate_subtree"
    if isinstance(move, CommitMove): return "commit"
    return "unknown"


def _serialise_move(move: Any) -> Dict[str, Any]:
    """Return a JSON-friendly dict of a parsed move. Used by the driver and
    by ``IterationRecord.parsed`` for offline inspection."""
    if isinstance(move, AddMove):
        return {
            "action": "add_nodes",
            "parent_id": move.parent_id,
            "children": [
                {"position": p, "spec": s, "code": c}
                for (p, s, c) in move.children
            ],
        }
    if isinstance(move, EditMove):
        return {
            "action": "edit_nodes", "parent_id": move.parent_id,
            "edits": dict(move.edits), "code_edits": dict(move.code_edits),
        }
    if isinstance(move, DeleteMove):
        return {"action": "delete_nodes", "parent_id": move.parent_id,
                "node_ids": list(move.node_ids)}
    if isinstance(move, DelegateMove):
        return {"action": "delegate_subtree",
                "parent_id": move.parent_id, "child_id": move.child_id}
    if isinstance(move, CommitMove):
        return {"action": "commit"}
    return {}


def _build_tuple(state: GameState, commit_result: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble the verified ``(problem, decomposition, sub-solutions)`` tuple
    that goes into the warm-start bank when commit succeeds."""
    tree_dict = state.tree.to_dict()
    solutions: Dict[str, str] = {}
    for nid, node in state.tree.nodes.items():
        bundle = state.cache.get_bundle(node)
        if bundle and bundle.passing_solution:
            solutions[nid] = bundle.passing_solution.get("code", "")
    return {
        "tid": state.tid,
        "session_id": state.session_id,
        "parent_spec": state.parent_spec,
        "tree": tree_dict,
        "solutions": solutions,
        "compose_results": {
            n: {"pass_count": c.pass_count, "total": c.total_attempts}
            for n, c in state.cache.v_proof_iter_cache.items() if c
        },
        "leakage_results": {
            n: {"pass_count": c.pass_count, "total": c.total_attempts}
            for n, c in state.cache.leakage_cache.items() if c
        },
        "derivability_results": {
            n: {"mean_rating": c.mean_rating, "passed": c.passed}
            for n, c in state.cache.derivability_cache.items() if c
        },
        "end_to_end_results": commit_result.get("end_to_end_results", {}),
        "committed_at_iteration": state.total_iterations,
    }

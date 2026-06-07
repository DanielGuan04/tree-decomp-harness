"""
Session driver — turn loop + sub-agent recursion.

``run_session`` is the entry point for a top-level decomposition session.
It builds the seed prompt, opens a fresh session on disk, then loops:

  1. Build the per-turn context (current tree, last eval report, metrics)
     as a user message.
  2. Ask the agent for its next move.
  3. Apply the move via :func:`decomp_harness.tools.emit_move`.
  4. If the move was ``delegate_subtree``, spawn a recursive sub-session
     rooted at the delegated child's spec (parent-blind: the sub-session
     does not see the calling session's parent spec or gold tests). On a
     successful sub-commit, the sub-tree is merged in under the delegated
     child node.
  5. Otherwise, continue until commit succeeds or the session is terminated
     by the runtime safety caps in :class:`decomp_harness.state.GameState`.

The session driver is intentionally thin. It contains no LLM-specific code;
the :class:`Agent` it receives can be a real Opus instance, a scripted
fixture, or any other backend.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agent import Agent, Message
from .clients import a10 as a10_client
from .clients.a10_multimodel import MultiModelA10Backend
from .moves import DelegateMove, parse_move, MoveParseError, MoveSemanticError
from .prompts.seed import build_seed_prompt
from .state import GameState, IterationRecord
from .tools import (
    emit_move, init_session, load_session,
    get_eval_report, get_session_metrics,
)
from .tree import ROOT_ID, spec_hash


log = logging.getLogger("decomp_harness.driver")


#: Hard cap on nested ``delegate_subtree`` depth — a runtime guardrail to
#: stop runaway delegation chains from spawning unboundedly. The thesis
#: harness ran with depth 2 (one level of delegation from the top-level
#: session); override via the ``max_subagent_depth`` argument when calling
#: :func:`run_session` if your problem class benefits from deeper trees.
DEFAULT_MAX_SUBAGENT_DEPTH = 2


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def run_session(
    tid: str,
    parent_spec: str,
    agent: Agent,
    session_id: str = "A",
    base: Optional[Path] = None,
    a10_backend: Optional[a10_client.TestGenBackend] = None,
    max_subagent_depth: int = DEFAULT_MAX_SUBAGENT_DEPTH,
    _current_depth: int = 0,
) -> Dict[str, Any]:
    """Drive one decomposition session to commit or budget exhaustion.

    Parameters
    ----------
    tid
        Task id. Use the canonical CC-O task id (e.g. ``"CCO-193_E"``) at the
        top level. Sub-sessions get a derived tid with ``__sub_`` in it so
        the runtime can identify them.
    parent_spec
        The root spec for this session.
    agent
        Anything implementing :class:`Agent`.
    session_id
        Human-readable session label. Two sessions on the same problem use
        e.g. ``"A"`` and ``"B"``.
    base
        Filesystem root for workspaces. ``None`` means the harness default.
    a10_backend
        Optional :class:`TestGenBackend`. If ``None`` and no backend was
        previously installed via :func:`decomp_harness.clients.a10.set_backend`,
        the driver auto-installs the thesis-faithful
        :class:`MultiModelA10Backend` (DeepSeek V3.2 + Kimi K2.5 + GPT-OSS
        120B via the configured Bedrock gateway, §3.4). Pass an explicit
        backend (e.g. :class:`ClaudeAgentA10Backend`) to override.
    max_subagent_depth
        Hard cap on nested ``delegate_subtree`` depth, defending against a
        runaway delegation chain.

    Returns
    -------
    A dict with ``committed`` (bool). On commit: ``tuple`` (the bank entry).
    On termination without commit: ``reason``.
    """
    if a10_backend is not None:
        a10_client.set_backend(a10_backend)
    elif a10_client._backend is None:
        a10_client.set_backend(MultiModelA10Backend())

    state = init_session(tid, session_id, parent_spec, base=base)
    system_prompt = build_seed_prompt(parent_spec)
    chat: List[Message] = [{"role": "user", "content": _initial_user_turn()}]

    while state.can_continue:
        raw = agent.respond(system_prompt, chat)
        chat.append({"role": "assistant", "content": raw})
        result = emit_move(state, raw)

        if result.get("committed"):
            log.info(f"session {tid}/{session_id} committed at iter {state.total_iterations}")
            return {"committed": True, "tuple": result["tuple"]}

        # Detect a delegate move from the last logged iteration; if present
        # spawn the sub-session before producing the next user turn.
        last = state.iterations[-1] if state.iterations else None
        if (last is not None
                and last.iteration_kind == "delegate_subtree"
                and last.accepted
                and _current_depth < max_subagent_depth):
            _handle_delegate(state, agent, base, last, _current_depth)

        chat.append({"role": "user", "content": _user_turn_from_outcome(state, result)})

    log.info(f"session {tid}/{session_id} terminated: {state.termination_reason}")
    return {"committed": False, "reason": state.termination_reason or "unknown"}


# ---------------------------------------------------------------------------
# Sub-session spawning
# ---------------------------------------------------------------------------
def _handle_delegate(
    state: GameState,
    agent: Agent,
    base: Optional[Path],
    last_iteration: IterationRecord,
    depth: int,
) -> None:
    """Run a parent-blind sub-session on the delegated child's spec; on
    success, merge the committed subtree under the delegated node."""
    parsed = last_iteration.parsed or {}
    child_id = parsed.get("child_id")
    if not child_id or not state.tree.has(child_id):
        log.warning(f"delegate target {child_id!r} missing; skipping spawn")
        return

    child = state.tree.get(child_id)
    sub_tid = f"{state.tid}__sub_{child_id}__v{depth + 1}"
    sub_session_id = f"sub_{state.session_id}_{child_id}"
    log.info(f"spawning sub-agent on {sub_tid} (depth {depth + 1})")

    sub_result = run_session(
        tid=sub_tid,
        parent_spec=child.spec,
        agent=agent,
        session_id=sub_session_id,
        base=base,
        _current_depth=depth + 1,
    )

    if sub_result.get("committed"):
        _merge_subtree_into(state, child_id, sub_result["tuple"])
        log.info(f"sub-agent on {child_id} committed; subtree merged")
    else:
        log.info(f"sub-agent on {child_id} did not commit: {sub_result.get('reason')}")


def _merge_subtree_into(state: GameState, anchor_id: str,
                        sub_tuple: Dict[str, Any]) -> None:
    """Graft the sub-session's committed tree under ``anchor_id`` in the
    calling session's tree, then re-anchor the cache entries by spec_hash.

    The sub-session's root *spec* and the calling session's
    ``anchor_id`` node *spec* are by construction identical, so the merge
    is by spec_hash: every node bundle the sub-session computed is carried
    over, and the children inserted under ``anchor_id`` adopt their
    structure from the sub-tuple's tree.
    """
    sub_tree = sub_tuple.get("tree", {})
    sub_solutions = sub_tuple.get("solutions", {})
    sub_root_children = sub_tree.get(ROOT_ID, {}).get("children_ids", [])
    if not sub_root_children:
        return

    # Replay the sub-tree under anchor_id by adding each sub-root child as a
    # direct child of anchor_id, then recursively under it.
    _attach_subtree_recursive(state, anchor_id, sub_tree, sub_root_children,
                              sub_solutions)


def _attach_subtree_recursive(state: GameState, anchor_id: str,
                              sub_tree: Dict[str, Dict],
                              sub_node_ids: List[str],
                              sub_solutions: Dict[str, str]) -> None:
    """Mirror sub-tree topology under ``anchor_id`` via add_children calls."""
    children_payload = []
    for sub_nid in sub_node_ids:
        sub_node = sub_tree.get(sub_nid, {})
        sub_spec = sub_node.get("spec", "")
        sub_code = sub_solutions.get(sub_nid)
        children_payload.append((None, sub_spec, sub_code))

    new_ids = state.tree.add_children(anchor_id, children_payload,
                                      iteration=state.total_iterations)

    for new_id, sub_nid in zip(new_ids, sub_node_ids):
        grand_children = sub_tree.get(sub_nid, {}).get("children_ids", [])
        if grand_children:
            _attach_subtree_recursive(state, new_id, sub_tree,
                                      grand_children, sub_solutions)


# ---------------------------------------------------------------------------
# Per-turn user-message builder
# ---------------------------------------------------------------------------
def _initial_user_turn() -> str:
    """The user-side message for turn 0: the situation summary. The agent
    reads it, then issues its first move."""
    return (
        "Session started. The parent problem is shown in the system prompt. "
        "Current tree size: 1 (just the root). Issue your first move."
    )


def _user_turn_from_outcome(state: GameState, last_outcome: Dict) -> str:
    """The user-side message produced after each accepted (or rejected)
    move. Summarises what changed and surfaces the latest eval report."""
    metrics = get_session_metrics(state)
    parts: List[str] = []

    if last_outcome.get("accepted"):
        parts.append(f"Move {last_outcome['move_idx']} accepted.")
        report = last_outcome.get("eval_report") or {}
        if report:
            parts.append(_summarise_eval_report(report))
    elif last_outcome.get("rejected_reason") == "malformed":
        parts.append(
            f"Your previous response was malformed JSON: "
            f"{last_outcome.get('error')}. Retry the same move."
        )
    elif last_outcome.get("rejected_reason") == "semantic":
        parts.append(
            f"Move rejected (semantic error): {last_outcome.get('error')}. "
            "Pick a different parent / child id and retry."
        )
    elif last_outcome.get("rejected_reason") == "commit_failed":
        parts.append("Commit attempt failed. Blockers:")
        for b in last_outcome.get("blockers", []):
            parts.append(f"  - {b['gate']} at {b.get('node')}: {b['reason']}")
    elif last_outcome.get("rejected_reason") == "commit_blocked":
        parts.append("Commit blocked until you emit one non-commit move first.")

    parts.append(
        f"Session metrics: {metrics['total_iterations']} iters total, "
        f"{metrics['commit_attempts']} commit attempt(s) so far."
    )
    return "\n".join(parts)


def _summarise_eval_report(report: Dict) -> str:
    parts: List[str] = []
    parent = report.get("parent_id")
    if parent:
        parts.append(f"Re-evaluated at parent {parent}:")
    for name, verdict in (report.get("verdicts") or {}).items():
        if name.startswith("sub:"):
            node = name.split(":", 1)[1]
            v_qc = verdict.get("v_qc")
            err = verdict.get("error")
            if v_qc == 1:
                parts.append(f"  - sub {node}: passes A10 tests")
            else:
                parts.append(f"  - sub {node}: FAILS A10 tests ({err or 'unknown'})")
        elif name == "compose":
            parts.append(
                f"  - compose: {verdict.get('pass_count', 0)}/"
                f"{verdict.get('total_attempts', 0)} attempts pass"
            )
    return "\n".join(parts) if parts else json.dumps(report)

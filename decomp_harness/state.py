"""
GameState — the full mutable state of one decomposition session.

A session is a single Opus agent's attempt to build and commit a verified
decomposition for one parent problem. The state contains:

* the current ``DecompositionTree``
* the per-node ``CacheState`` (solutions, test banks, gate verdicts)
* iteration counters and an iteration log
* lightweight cost accounting

State serializes to JSON so a session can be resumed if interrupted.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .caching import CacheState
from .config import MAX_TREE_SIZE
from .tree import DecompositionTree, ROOT_ID
from .workspace import Workspace


# Iteration guardrails. The thesis describes the harness as letting Opus
# choose when to commit; these constants are a runtime safety net that
# prevents an agent from spinning indefinitely on a single problem.
MAX_NONCOMMIT_MOVES = 24
MAX_TOTAL_ITERATIONS = 48
SUBAGENT_MAX_NONCOMMIT_MOVES = 16
SUBAGENT_MAX_TOTAL_ITERATIONS = 32

# Marker substring in a tid that identifies the session as a sub-agent
# spawned by ``delegate_subtree`` rather than a top-level session.
SUBAGENT_TID_MARKER = "__sub_"


def is_subagent_tid(tid: str) -> bool:
    return SUBAGENT_TID_MARKER in tid


def max_noncommit_moves_for(tid: str) -> int:
    return SUBAGENT_MAX_NONCOMMIT_MOVES if is_subagent_tid(tid) else MAX_NONCOMMIT_MOVES


def max_total_iterations_for(tid: str) -> int:
    return SUBAGENT_MAX_TOTAL_ITERATIONS if is_subagent_tid(tid) else MAX_TOTAL_ITERATIONS


@dataclass
class IterationRecord:
    """One Opus turn: either a commit attempt, an accepted non-commit move,
    or a malformed/semantically-invalid response. The harness logs every turn
    to ``moves.jsonl`` for offline inspection."""
    iteration_idx: int
    iteration_kind: str  # 'add_nodes' | 'edit_nodes' | 'delete_nodes' | 'delegate_subtree' | 'commit' | 'parse_fail'
    move_idx: Optional[int] = None
    commit_idx: Optional[int] = None
    raw_response: str = ""
    parsed: Optional[Dict] = None
    parse_error: Optional[str] = None
    semantic_error: Optional[str] = None
    target_parent_id: Optional[str] = None
    accepted: bool = False
    rejected_reason: Optional[str] = None  # 'malformed' | 'malformed_after_retry' | 'semantic' | 'commit_failed'
    commit_blockers: Optional[List[Dict]] = None
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))


@dataclass
class GameState:
    """Mutable per-session state. One ``GameState`` per Opus session."""

    tid: str                                 # task id (CC-O TID, or "<tid>__sub_<...>" for a delegated sub-agent)
    session_id: str                          # session label (e.g. "worker_3")
    workspace_root: str                      # filesystem dir for this session's artifacts

    parent_spec: str                         # the root spec (immutable for the session)
    tree: DecompositionTree = field(default_factory=DecompositionTree)
    cache: CacheState = field(default_factory=CacheState)

    moves_used: int = 0                      # accepted non-commit moves
    total_iterations: int = 0                # all Opus turns (including failed commits and parse failures)
    commit_attempts: int = 0
    committed: bool = False
    committed_tuple: Optional[Dict] = None

    # One-malformed-retry rule: first malformed JSON gets a retry; a second
    # malformed JSON in a row counts as a normal move (i.e. burns budget).
    pending_parser_retry: bool = False

    # One-commit-attempt-per-tree-state rule: after any commit attempt
    # (passed or failed), block further commit attempts until the next
    # accepted non-commit move.
    commit_blocked_until_next_move: bool = False

    iterations: List[IterationRecord] = field(default_factory=list)

    # Cost accounting (auto-tracked).
    opus_calls: int = 0
    a10_calls: int = 0
    qwen_attempts: int = 0
    qwen_leakage_attempts: int = 0
    dollars_so_far: float = 0.0

    # Infra errors observed since the last accepted move (cleared on move).
    errors_since_last_move: List[Dict] = field(default_factory=list)

    @classmethod
    def fresh(cls, tid: str, session_id: str, parent_spec: str,
              workspace_root: str) -> "GameState":
        return cls(
            tid=tid,
            session_id=session_id,
            workspace_root=workspace_root,
            parent_spec=parent_spec,
            tree=DecompositionTree.with_root(parent_spec),
            cache=CacheState(),
        )

    # ------------------------------------------------------------------
    # Lazy properties
    # ------------------------------------------------------------------
    @property
    def workspace(self) -> Workspace:
        return Workspace(tid=self.tid, session_id=self.session_id,
                         root=Path(self.workspace_root))

    @property
    def max_noncommit_moves(self) -> int:
        return max_noncommit_moves_for(self.tid)

    @property
    def max_total_iterations(self) -> int:
        return max_total_iterations_for(self.tid)

    @property
    def remaining_moves(self) -> int:
        return self.max_noncommit_moves - self.moves_used

    @property
    def remaining_iterations(self) -> int:
        return self.max_total_iterations - self.total_iterations

    @property
    def can_continue(self) -> bool:
        if self.committed:
            return False
        return (self.moves_used < self.max_noncommit_moves
                and self.total_iterations < self.max_total_iterations)

    @property
    def termination_reason(self) -> Optional[str]:
        if self.committed:
            return "committed"
        if self.moves_used >= self.max_noncommit_moves:
            return "noncommit_moves_exhausted"
        if self.total_iterations >= self.max_total_iterations:
            return "iterations_exhausted"
        return None

    @property
    def is_subagent(self) -> bool:
        return is_subagent_tid(self.tid)

    # ------------------------------------------------------------------
    # Bookkeeping
    # ------------------------------------------------------------------
    def log_iteration(self, rec: IterationRecord) -> None:
        self.iterations.append(rec)
        ws = self.workspace
        ws.ensure_dirs()
        ws.append_jsonl(ws.moves_jsonl, asdict(rec))

    def log_infra_error(self, error_class: str, error_msg: str,
                        extra: Optional[Dict] = None) -> None:
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "error_class": error_class,
            "error_msg": error_msg,
            **(extra or {}),
        }
        self.errors_since_last_move.append(rec)
        self.workspace.write_json(self.workspace.infra_error_json(), rec)

    def reset_errors_since_last_move(self) -> None:
        self.errors_since_last_move = []

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict:
        return {
            "tid": self.tid,
            "session_id": self.session_id,
            "workspace_root": self.workspace_root,
            "parent_spec": self.parent_spec,
            "tree": self.tree.to_dict(),
            "cache": self.cache.to_dict(),
            "moves_used": self.moves_used,
            "total_iterations": self.total_iterations,
            "commit_attempts": self.commit_attempts,
            "committed": self.committed,
            "committed_tuple": self.committed_tuple,
            "pending_parser_retry": self.pending_parser_retry,
            "commit_blocked_until_next_move": self.commit_blocked_until_next_move,
            "iterations": [asdict(it) for it in self.iterations],
            "opus_calls": self.opus_calls,
            "a10_calls": self.a10_calls,
            "qwen_attempts": self.qwen_attempts,
            "qwen_leakage_attempts": self.qwen_leakage_attempts,
            "dollars_so_far": self.dollars_so_far,
            "errors_since_last_move": list(self.errors_since_last_move),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "GameState":
        s = cls(
            tid=d["tid"],
            session_id=d["session_id"],
            workspace_root=d["workspace_root"],
            parent_spec=d["parent_spec"],
        )
        s.tree = DecompositionTree.from_dict(d["tree"])
        s.cache = CacheState.from_dict(d["cache"])
        s.moves_used = d.get("moves_used", 0)
        s.total_iterations = d.get("total_iterations", 0)
        s.commit_attempts = d.get("commit_attempts", 0)
        s.committed = d.get("committed", False)
        s.commit_blocked_until_next_move = d.get("commit_blocked_until_next_move", False)
        s.committed_tuple = d.get("committed_tuple")
        s.pending_parser_retry = d.get("pending_parser_retry", False)
        s.iterations = [IterationRecord(**it) for it in d.get("iterations", [])]
        s.opus_calls = d.get("opus_calls", 0)
        s.a10_calls = d.get("a10_calls", 0)
        s.qwen_attempts = d.get("qwen_attempts", 0)
        s.qwen_leakage_attempts = d.get("qwen_leakage_attempts", 0)
        s.dollars_so_far = d.get("dollars_so_far", 0.0)
        s.errors_since_last_move = list(d.get("errors_since_last_move", []))
        return s

    def save(self) -> None:
        ws = self.workspace
        ws.ensure_dirs()
        ws.write_json(ws.state_json, self.to_dict())

    @classmethod
    def load(cls, tid: str, session_id: str, base: Path) -> "GameState":
        ws = Workspace.for_session(tid, session_id, base=base)
        return cls.from_dict(json.loads(ws.state_json.read_text()))

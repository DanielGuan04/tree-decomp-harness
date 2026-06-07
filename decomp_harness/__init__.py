"""
decomp_harness — Move-based agentic harness for hierarchical problem decomposition.

A Claude Opus 4.6 agent plays a turn-based game over a tree of sub-problems.
Each turn, the agent issues one of five moves (add / edit / delete / delegate / commit).
A commit is accepted only when all five validity gates pass:

  1. Per-sub validity:        every leaf has a passing Opus solution against its test bank
  2. Internal-node compose:   each internal node composes from its children's solutions
  3. Anti-leakage:            spec-only prompts fail all K=32 spec-class solver attempts
  4. Spec-derivability:       a gold-blind Opus judge rates the decomposition >= 5/10
  5. End-to-end compose:      the spec-class solver alone composes the whole tree

This implements §3.7 and §4.8 of:
    Daniel Guan, "Decomposition in Code Generation", MEng thesis, MIT EECS, 2026.
"""

from decomp_harness.agent import (
    Agent, BedrockOpusAgent, ClaudeAgentSDKAgent, ScriptedAgent,
)
from decomp_harness.clients.a10_multimodel import MultiModelA10Backend
from decomp_harness.clients.a10_simple import ClaudeAgentA10Backend
from decomp_harness.derivability_judge import judge_derivability
from decomp_harness.driver import run_session
from decomp_harness.evaluator import evaluate_commit
from decomp_harness.moves import Move, parse_move
from decomp_harness.state import GameState
from decomp_harness.tools import emit_move, init_session, load_session
from decomp_harness.tree import DecompositionTree, Node, ROOT_ID

__all__ = [
    # Core data
    "DecompositionTree", "Node", "ROOT_ID", "GameState",
    # Moves
    "Move", "parse_move",
    # Agent + driver
    "Agent", "ClaudeAgentSDKAgent", "BedrockOpusAgent", "ScriptedAgent",
    "run_session",
    # A10 backends — thesis-faithful default, plus a lighter agent-driven option
    "MultiModelA10Backend", "ClaudeAgentA10Backend",
    # Lower-level tools
    "init_session", "load_session", "emit_move",
    # Gates
    "evaluate_commit", "judge_derivability",
]

__version__ = "0.1.0"

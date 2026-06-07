"""
Move parser and validator.

Each Opus turn emits one move. There are five move types:

* ``add_nodes(parent_id, [{position, spec, code?}, ...])``       — insert children
* ``edit_nodes(parent_id, {child_id: new_spec, ...})``           — atomic spec edits
* ``delete_nodes(parent_id, [child_id, ...])``                   — remove subtrees (archived)
* ``delegate_subtree(parent_id, child_id)``                      — spawn a parent-blind sub-agent
* ``commit``                                                     — attempt to terminate the game

Non-commit moves target a single parent. Errors split into two kinds:

* ``MoveParseError`` (malformed JSON / wrong schema) triggers the
  one-malformed-retry rule: the first malformed response is retried free of
  charge; a second consecutive malformed response burns a turn.
* ``MoveSemanticError`` (parent_id missing, child_id not a direct child,
  tree-size cap, ...) is returned to Opus as a normal eval-style error and
  Opus is expected to retry within the same turn slot.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .config import MAX_TREE_SIZE
from .tree import DecompositionTree


ACTION_ADD = "add_nodes"
ACTION_EDIT = "edit_nodes"
ACTION_DELETE = "delete_nodes"
ACTION_DELEGATE = "delegate_subtree"
ACTION_COMMIT = "commit"

VALID_ACTIONS = {ACTION_ADD, ACTION_EDIT, ACTION_DELETE, ACTION_DELEGATE, ACTION_COMMIT}


# ---------------------------------------------------------------------------
# Parsed move shapes
# ---------------------------------------------------------------------------
@dataclass
class AddMove:
    parent_id: str
    # (position, spec, codes). position may be None (append); codes may be None
    # (use Opus K=3 sampling) or a list of 1-3 agent-supplied candidate codes.
    children: List[Tuple[Optional[int], str, Optional[List[str]]]]


@dataclass
class EditMove:
    parent_id: str
    edits: Dict[str, str]  # node_id -> new_spec
    code_edits: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class DeleteMove:
    parent_id: str
    node_ids: List[str]


@dataclass
class DelegateMove:
    parent_id: str
    child_id: str


@dataclass
class CommitMove:
    pass


Move = Any  # Union[AddMove, EditMove, DeleteMove, DelegateMove, CommitMove]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class MoveParseError(Exception):
    """JSON parse or schema validation failure (malformed move)."""


class MoveSemanticError(Exception):
    """Move parses but is not applicable to the current tree."""


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------
def parse_move(raw_text: str, tree: DecompositionTree,
               max_tree_size: int = MAX_TREE_SIZE) -> Move:
    """Parse a raw Opus response into a validated ``Move`` against ``tree``."""
    obj = _parse_json(raw_text)
    action = obj.get("action")
    if action not in VALID_ACTIONS:
        raise MoveParseError(
            f"Missing or invalid 'action'. Got {action!r}. "
            f"Must be one of: {sorted(VALID_ACTIONS)}."
        )

    if action == ACTION_COMMIT:
        return CommitMove()

    parent_id = obj.get("parent_id")
    if not isinstance(parent_id, str):
        raise MoveParseError(f"'{action}' missing required 'parent_id' (string).")
    if not tree.has(parent_id):
        raise MoveSemanticError(f"parent_id={parent_id!r} not in tree.")

    parsers = {
        ACTION_ADD: lambda: _parse_add(obj, parent_id, tree, max_tree_size),
        ACTION_EDIT: lambda: _parse_edit(obj, parent_id, tree),
        ACTION_DELETE: lambda: _parse_delete(obj, parent_id, tree),
        ACTION_DELEGATE: lambda: _parse_delegate(obj, parent_id, tree),
    }
    return parsers[action]()


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------
_FENCED_BLOCK_RE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)\n```", re.DOTALL)


def _parse_json(raw_text: str) -> Dict:
    """Find and parse a JSON object embedded in ``raw_text``.

    Real agent responses interleave reasoning, a fenced ``json`` block with
    the move, and trailing commentary. The parser tries three strategies in
    order:

    1. The **last** ``\\`\\`\\`json ... \\`\\`\\``` block in the response
       (agents that reason then emit the move land here).
    2. The whole text, after stripping a single outer fence (terse responses
       that are just ``\\`\\`\\`json ... \\`\\`\\``` with no narration).
    3. Substring from the first ``{`` to the last ``}`` (legacy fallback).

    The first strategy that parses as a JSON object wins.
    """
    text = raw_text.strip()

    fenced = _FENCED_BLOCK_RE.findall(text)
    for block in reversed(fenced):
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    if text.startswith("```"):
        stripped = "\n".join(
            line for line in text.split("\n")
            if not line.startswith("```")
        ).strip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    if start == -1:
        raise MoveParseError("No JSON object found in response.")
    end = text.rfind("}")
    if end == -1 or end <= start:
        raise MoveParseError("No closing '}' found.")
    try:
        parsed = json.loads(text[start:end + 1])
        if isinstance(parsed, dict):
            return parsed
        raise MoveParseError(f"Expected a JSON object, got {type(parsed).__name__}.")
    except json.JSONDecodeError as e:
        raise MoveParseError(f"JSON parse error: {e}") from e


# ---------------------------------------------------------------------------
# Field normalization
# ---------------------------------------------------------------------------
def _normalize_codes(code: object, ctx: str) -> Optional[List[str]]:
    """Normalize an agent-provided 'code' field into ``Optional[List[str]]`` of
    1-3 non-empty candidates. ``None`` or empty/missing input returns ``None``
    (the harness falls back to Opus K=3 sampling)."""
    if code is None:
        return None
    if isinstance(code, str):
        return [code] if code.strip() else None
    if isinstance(code, list):
        if not code:
            return None
        if len(code) > 3:
            raise MoveParseError(f"{ctx}: list must have 1-3 entries, got {len(code)}.")
        out: List[str] = []
        for j, c in enumerate(code):
            if not isinstance(c, str):
                raise MoveParseError(f"{ctx}[{j}]: must be string, got {type(c).__name__}.")
            if not c.strip():
                raise MoveParseError(f"{ctx}[{j}]: empty string not allowed.")
            out.append(c)
        return out
    raise MoveParseError(f"{ctx}: must be string, list of 1-3 strings, or omitted.")


# ---------------------------------------------------------------------------
# Per-action parsers
# ---------------------------------------------------------------------------
def _parse_add(obj: Dict, parent_id: str, tree: DecompositionTree,
               max_tree_size: int) -> AddMove:
    children = obj.get("children")
    if not isinstance(children, list) or not children:
        raise MoveParseError("'add_nodes' requires non-empty 'children' list.")

    parsed: List[Tuple[Optional[int], str, Optional[List[str]]]] = []
    for i, c in enumerate(children):
        if not isinstance(c, dict):
            raise MoveParseError(f"children[{i}]: must be a dict, got {type(c).__name__}.")
        spec = c.get("spec")
        if not isinstance(spec, str) or not spec.strip():
            raise MoveParseError(f"children[{i}]: missing non-empty 'spec' string.")
        pos = c.get("position")
        if pos is not None:
            if not isinstance(pos, int):
                raise MoveParseError(f"children[{i}].position: must be int or omitted.")
            if pos < 0:
                raise MoveParseError(f"children[{i}].position: must be >= 0, got {pos}.")
        codes = _normalize_codes(c.get("code"), ctx=f"children[{i}].code")
        parsed.append((pos, spec, codes))

    if tree.size + len(parsed) > max_tree_size:
        raise MoveSemanticError(
            f"add_nodes would push tree size to {tree.size + len(parsed)}, "
            f"exceeds cap of {max_tree_size}."
        )

    return AddMove(parent_id=parent_id, children=parsed)


def _parse_edit(obj: Dict, parent_id: str, tree: DecompositionTree) -> EditMove:
    edits_obj = obj.get("edits")
    if not isinstance(edits_obj, dict) or not edits_obj:
        raise MoveParseError("'edit_nodes' requires non-empty 'edits' dict.")

    parent = tree.get(parent_id)
    spec_edits: Dict[str, str] = {}
    code_edits: Dict[str, List[str]] = {}
    for nid, payload in edits_obj.items():
        if nid not in parent.children_ids:
            raise MoveSemanticError(
                f"edit_nodes: {nid!r} is not a direct child of parent {parent_id!r}."
            )
        new_spec: Optional[str] = None
        raw_code = None
        if isinstance(payload, dict):
            new_spec = payload.get("new_spec")
            raw_code = payload.get("code")
        elif isinstance(payload, str):
            new_spec = payload
        if not isinstance(new_spec, str) or not new_spec.strip():
            raise MoveParseError(
                f"edits[{nid!r}]: must be a non-empty string or "
                "{\"new_spec\": \"...\"}."
            )
        spec_edits[nid] = new_spec
        codes = _normalize_codes(raw_code, ctx=f"edits[{nid!r}].code")
        if codes:
            code_edits[nid] = codes

    return EditMove(parent_id=parent_id, edits=spec_edits, code_edits=code_edits)


def _parse_delete(obj: Dict, parent_id: str, tree: DecompositionTree) -> DeleteMove:
    node_ids = obj.get("node_ids")
    if not isinstance(node_ids, list) or not node_ids:
        raise MoveParseError("'delete_nodes' requires non-empty 'node_ids' list.")

    parent = tree.get(parent_id)
    for nid in node_ids:
        if not isinstance(nid, str):
            raise MoveParseError(f"node_ids: must be strings, got {type(nid).__name__}.")
        if nid not in parent.children_ids:
            raise MoveSemanticError(
                f"delete_nodes: {nid!r} is not a direct child of {parent_id!r}."
            )

    return DeleteMove(parent_id=parent_id, node_ids=list(node_ids))


def _parse_delegate(obj: Dict, parent_id: str, tree: DecompositionTree) -> DelegateMove:
    child_id = obj.get("child_id")
    if not isinstance(child_id, str):
        raise MoveParseError("'delegate_subtree' requires 'child_id' (string).")
    parent = tree.get(parent_id)
    if child_id not in parent.children_ids:
        raise MoveSemanticError(
            f"delegate_subtree: {child_id!r} is not a direct child of {parent_id!r}."
        )
    return DelegateMove(parent_id=parent_id, child_id=child_id)

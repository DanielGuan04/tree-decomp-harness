"""Tests for the move parser."""
from __future__ import annotations

import json

import pytest

from decomp_harness.moves import (
    AddMove, CommitMove, DelegateMove, DeleteMove, EditMove,
    MoveParseError, MoveSemanticError, parse_move,
)
from decomp_harness.tree import DecompositionTree, ROOT_ID


def _tree_with(specs):
    t = DecompositionTree.with_root("root spec")
    if specs:
        t.add_children(ROOT_ID, [(None, s) for s in specs], iteration=1)
    return t


def test_parse_add_with_positions_and_codes():
    t = _tree_with([])
    raw = '{"action": "add_nodes", "parent_id": "root", "children": [' \
          '{"spec": "X", "position": 0}, ' \
          '{"spec": "Y", "code": "print(1)"}]}'
    move = parse_move(raw, t)
    assert isinstance(move, AddMove)
    assert move.parent_id == "root"
    assert len(move.children) == 2
    assert move.children[0] == (0, "X", None)
    assert move.children[1] == (None, "Y", ["print(1)"])


def test_parse_edit_targets_direct_children():
    t = _tree_with(["A", "B"])
    raw = '{"action": "edit_nodes", "parent_id": "root", "edits": {"1": "newA"}}'
    move = parse_move(raw, t)
    assert isinstance(move, EditMove)
    assert move.edits == {"1": "newA"}


def test_parse_edit_rejects_non_child():
    t = _tree_with(["A", "B"])
    raw = '{"action": "edit_nodes", "parent_id": "root", "edits": {"99": "x"}}'
    with pytest.raises(MoveSemanticError, match="not a direct child"):
        parse_move(raw, t)


def test_parse_delete():
    t = _tree_with(["A", "B"])
    raw = '{"action": "delete_nodes", "parent_id": "root", "node_ids": ["2"]}'
    move = parse_move(raw, t)
    assert isinstance(move, DeleteMove) and move.node_ids == ["2"]


def test_parse_delegate():
    t = _tree_with(["A"])
    raw = '{"action": "delegate_subtree", "parent_id": "root", "child_id": "1"}'
    move = parse_move(raw, t)
    assert isinstance(move, DelegateMove)
    assert move.parent_id == "root" and move.child_id == "1"


def test_parse_commit():
    t = _tree_with(["A"])
    move = parse_move('{"action": "commit"}', t)
    assert isinstance(move, CommitMove)


def test_parse_strips_markdown_fence():
    t = _tree_with([])
    raw = '```json\n{"action": "commit"}\n```'
    assert isinstance(parse_move(raw, t), CommitMove)


def test_parse_rejects_unknown_action():
    t = _tree_with([])
    with pytest.raises(MoveParseError, match="invalid 'action'"):
        parse_move('{"action": "wiggle"}', t)


def test_parse_rejects_missing_parent_id():
    t = _tree_with([])
    with pytest.raises(MoveParseError, match="missing required 'parent_id'"):
        parse_move('{"action": "add_nodes", "children": []}', t)


def test_parse_rejects_unknown_parent_id():
    t = _tree_with([])
    with pytest.raises(MoveSemanticError, match="not in tree"):
        parse_move('{"action": "add_nodes", "parent_id": "ghost", "children": [{"spec": "x"}]}', t)


def test_add_respects_tree_size_cap():
    t = _tree_with([])
    too_many = [{"spec": f"sub_{i}"} for i in range(51)]
    raw = json.dumps({"action": "add_nodes", "parent_id": "root", "children": too_many})
    with pytest.raises(MoveSemanticError, match="exceeds cap of 50"):
        parse_move(raw, t)

"""Tests for the tree primitives."""
from __future__ import annotations

import pytest

from decomp_harness.tree import (
    DecompositionTree, Node, ROOT_ID, child_id, parent_id_of, spec_hash,
)


def test_child_id_of_root_is_one_indexed():
    assert child_id(ROOT_ID, 0) == "1"
    assert child_id(ROOT_ID, 4) == "5"


def test_child_id_of_internal_node_dot_separates():
    assert child_id("2", 0) == "2.1"
    assert child_id("2.3", 1) == "2.3.2"


def test_parent_id_of_inverts_child_id():
    assert parent_id_of("1") == ROOT_ID
    assert parent_id_of("2.3") == "2"
    assert parent_id_of("2.3.4") == "2.3"
    assert parent_id_of(ROOT_ID) is None


def test_with_root_initialises_one_node():
    t = DecompositionTree.with_root("the parent spec")
    assert t.size == 1
    assert t.root.node_id == ROOT_ID
    assert t.root.spec == "the parent spec"
    assert t.root.is_leaf and t.root.is_root


def test_add_children_appends_when_position_is_none():
    t = DecompositionTree.with_root("root")
    t.add_children(ROOT_ID, [(None, "sub one"), (None, "sub two")], iteration=1)
    assert [n.spec for n in (t.get("1"), t.get("2"))] == ["sub one", "sub two"]
    assert t.root.children_ids == ["1", "2"]


def test_add_children_at_position_renumbers_siblings():
    t = DecompositionTree.with_root("root")
    t.add_children(ROOT_ID, [(None, "A"), (None, "B"), (None, "C")], iteration=1)
    # Insert "X" at position 1 (between A and B).
    t.add_children(ROOT_ID, [(1, "X")], iteration=2)
    assert t.root.children_ids == ["1", "2", "3", "4"]
    assert [t.get(cid).spec for cid in t.root.children_ids] == ["A", "X", "B", "C"]
    # "B" was at id "2", now at "3". The rename map records that.
    assert t.last_renames["2"] == "3"


def test_delete_archives_subtree_and_renumbers():
    t = DecompositionTree.with_root("root")
    t.add_children(ROOT_ID, [(None, "A"), (None, "B"), (None, "C")], iteration=1)
    removed = t.delete_children(ROOT_ID, ["2"])
    assert len(removed) == 1 and removed[0].spec == "B"
    # "C" shifted from "3" to "2".
    assert t.root.children_ids == ["1", "2"]
    assert [t.get(cid).spec for cid in t.root.children_ids] == ["A", "C"]
    assert t.last_renames.get("3") == "2"


def test_edit_node_spec_changes_spec_but_keeps_id():
    t = DecompositionTree.with_root("root")
    t.add_children(ROOT_ID, [(None, "old spec")], iteration=1)
    t.edit_node_spec("1", "new spec", iteration=2)
    assert t.get("1").spec == "new spec"
    assert t.get("1").spec_set_at_iteration == 2


def test_root_spec_is_immutable():
    t = DecompositionTree.with_root("root")
    with pytest.raises(ValueError, match="Root spec is immutable"):
        t.edit_node_spec(ROOT_ID, "new", iteration=1)


def test_spec_hash_is_stable_and_short():
    h1 = spec_hash("some spec text")
    h2 = spec_hash("some spec text")
    assert h1 == h2
    assert len(h1) == 16
    assert spec_hash("a") != spec_hash("b")


def test_descendants_and_ancestors():
    t = DecompositionTree.with_root("root")
    t.add_children(ROOT_ID, [(None, "A"), (None, "B")], iteration=1)
    t.add_children("1", [(None, "A.1"), (None, "A.2")], iteration=2)
    assert sorted(t.descendants(ROOT_ID)) == ["1", "1.1", "1.2", "2"]
    assert t.ancestors("1.1") == [ROOT_ID, "1"]
    assert t.ancestors(ROOT_ID) == []

"""Tests for the cache layer: key validity, rename-aware migration, archival."""
from __future__ import annotations

from decomp_harness.caching import (
    CacheState, LeakageCache, NodeBundle, VProofIterCache,
)
from decomp_harness.tree import DecompositionTree, ROOT_ID, spec_hash


def _tree_with_two_subs():
    t = DecompositionTree.with_root("root spec")
    t.add_children(ROOT_ID, [(None, "sub A"), (None, "sub B")], iteration=1)
    return t


def test_node_bundle_round_trip():
    t = _tree_with_two_subs()
    cache = CacheState()
    node = t.get("1")
    bundle = NodeBundle(spec=node.spec, spec_hash=spec_hash(node.spec),
                        v_qc=1, passing_solution={"code": "print(1)"})
    cache.put_bundle(bundle)
    assert cache.has_bundle(node)
    assert cache.get_bundle(node).v_qc == 1


def test_compose_status_valid_when_key_matches():
    t = _tree_with_two_subs()
    cache = CacheState()
    p_hash, child_hashes = cache.expected_compose_key(t, ROOT_ID)
    cache.v_proof_iter_cache[ROOT_ID] = VProofIterCache(
        parent_spec_hash=p_hash,
        children_spec_hashes_ordered=child_hashes,
        pass_rate=0.5, pass_count=8, total_attempts=16, attempts=[],
    )
    assert cache.v_proof_iter_status(t, ROOT_ID) == "valid"


def test_compose_status_stale_when_child_changes():
    t = _tree_with_two_subs()
    cache = CacheState()
    p_hash, child_hashes = cache.expected_compose_key(t, ROOT_ID)
    cache.v_proof_iter_cache[ROOT_ID] = VProofIterCache(
        parent_spec_hash=p_hash,
        children_spec_hashes_ordered=child_hashes,
        pass_rate=0.5, pass_count=8, total_attempts=16, attempts=[],
    )
    # Edit a child's spec; the key for root no longer matches.
    t.edit_node_spec("1", "sub A revised", iteration=2)
    assert cache.v_proof_iter_status(t, ROOT_ID) == "stale"


def test_compose_status_missing_when_not_computed():
    t = _tree_with_two_subs()
    cache = CacheState()
    assert cache.v_proof_iter_status(t, ROOT_ID) == "missing"


def test_leakage_status_order_insensitive():
    t = _tree_with_two_subs()
    cache = CacheState()
    p_hash = spec_hash(t.get(ROOT_ID).spec)
    child_set = frozenset(spec_hash(t.get(cid).spec) for cid in ("1", "2"))
    cache.leakage_cache[ROOT_ID] = LeakageCache(
        parent_spec_hash=p_hash, children_spec_hashes_set=child_set,
        pass_count=0, total_attempts=32, attempts=[],
    )
    assert cache.leakage_status(t, ROOT_ID) == "valid"


def test_rename_caches_migrates_node_ids():
    t = _tree_with_two_subs()
    cache = CacheState()
    cache.v_proof_iter_cache["2"] = VProofIterCache(
        parent_spec_hash="hash_2",
        children_spec_hashes_ordered=(),
        pass_rate=0.0, pass_count=0, total_attempts=16, attempts=[],
    )
    cache.rename_caches({"2": "3"})
    assert "3" in cache.v_proof_iter_cache
    assert "2" not in cache.v_proof_iter_cache


def test_archive_subtree_snapshots_specs_and_bundles():
    t = _tree_with_two_subs()
    t.add_children("1", [(None, "sub A.1")], iteration=2)
    cache = CacheState()
    cache.put_bundle(NodeBundle(spec=t.get("1").spec,
                                spec_hash=spec_hash(t.get("1").spec),
                                v_qc=1))
    archive = cache.archive_subtree(t, "1", "move_001__1", deleted_at_iteration=2)
    assert archive.root_spec == "sub A"
    assert len(archive.tree_snapshot) == 2   # node 1 + its child 1.1
    assert spec_hash("sub A") in archive.bundles
    assert cache.find_archived_by_spec("sub A") is archive

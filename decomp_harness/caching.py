"""
Per-node cache state and invalidation.

The harness re-evaluates only the necessary subtree after each non-commit
move, reusing cached gate verdicts for everything else. Three caches are kept,
keyed for fast lookup and rebuilt only when their key changes:

* ``bundles``           : ``spec_hash -> NodeBundle``       (per-node solutions + A10 tests + v_qc)
* ``v_proof_iter_cache``: ``node_id   -> VProofIterCache``  (per-internal-node compose verdict)
* ``leakage_cache``     : ``node_id   -> LeakageCache``     (per-internal-node anti-leakage verdict)
* ``derivability_cache``: ``node_id   -> DerivabilityCache``(per-internal-node spec-derivability verdict)

Invalidation rules (one-level-up):

* ``edit_nodes(P, {C: new_spec})``  → C's bundle is recomputed (new spec_hash);
                                       C's own compose + leakage + derivability are invalidated;
                                       P's compose + leakage + derivability are invalidated.
* ``add_nodes(P, ...)``              → P's compose + leakage + derivability invalidated.
* ``delete_nodes(P, ...)``           → P's compose + leakage + derivability invalidated;
                                       deleted subtree archived.

A ``decomposition_stale`` flag tracks semantic drift: when a node N's spec is
edited, the harness marks every descendant of N as decomposition_stale so the
agent can see at a glance which subtrees were touched. The flag clears on a
descendant when (a) the agent edits/deletes that descendant or (b) compose at
the edited internal node passes (i.e. the change was harmless).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, FrozenSet, List, Optional, Tuple

from .tree import DecompositionTree, Node, ROOT_ID, spec_hash


# ---------------------------------------------------------------------------
# Cache value shapes
# ---------------------------------------------------------------------------
@dataclass
class NodeBundle:
    """Per-node cached artifacts. Keyed by spec_hash."""
    spec: str
    spec_hash: str
    a10_tests: Optional[List[Dict]] = None
    a10_meta: Optional[Dict] = None
    opus_attempts: Optional[List[Dict]] = None      # K=3 per-sub validity samples
    v_qc: Optional[int] = None                      # 0 / 1; None until computed
    passing_solution: Optional[Dict] = None
    computed_at_iteration: Optional[int] = None
    error: Optional[str] = None
    # mtime of the consensus.json that produced this v_qc — lets the evaluator
    # detect a fresh A10 round and invalidate v_qc=0 entries it has superseded.
    a10_consensus_mtime: Optional[float] = None

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "NodeBundle":
        d = dict(d)
        d.setdefault("a10_consensus_mtime", None)
        return cls(**d)


@dataclass
class VProofIterCache:
    """Internal-node compose verdict (gate 2). Spec-class solver, K=16
    attempts with children's solutions in the compose context."""
    parent_spec_hash: str
    children_spec_hashes_ordered: Tuple[str, ...]
    pass_rate: float
    pass_count: int
    total_attempts: int
    attempts: List[Dict]
    most_common_failure: Optional[str] = None
    computed_at_iteration: Optional[int] = None

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["children_spec_hashes_ordered"] = list(self.children_spec_hashes_ordered)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "VProofIterCache":
        d = dict(d)
        d["children_spec_hashes_ordered"] = tuple(d["children_spec_hashes_ordered"])
        return cls(**d)


@dataclass
class LeakageCache:
    """Internal-node anti-leakage verdict (gate 3). Spec-class solver, K=32
    spec-only attempts. The gate REJECTS if any attempt passes."""
    parent_spec_hash: str
    children_spec_hashes_set: FrozenSet[str]
    pass_count: int
    total_attempts: int
    attempts: List[Dict]
    computed_at_iteration: Optional[int] = None

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["children_spec_hashes_set"] = sorted(self.children_spec_hashes_set)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "LeakageCache":
        d = dict(d)
        d["children_spec_hashes_set"] = frozenset(d["children_spec_hashes_set"])
        return cls(**d)


@dataclass
class DerivabilityCache:
    """Internal-node spec-derivability verdict (gate 4). Opus 4.6 LLM judge,
    gold-blind: parent + sub specs only. ``passed`` is True iff
    ``mean_rating >= threshold``."""
    parent_spec_hash: str
    children_spec_hashes_set: FrozenSet[str]
    mean_rating: float
    ratings: List[int]
    generations: List[str]
    threshold: float
    passed: bool
    computed_at_iteration: Optional[int] = None
    n_parse_failures: int = 0

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["children_spec_hashes_set"] = sorted(self.children_spec_hashes_set)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "DerivabilityCache":
        d = dict(d)
        d["children_spec_hashes_set"] = frozenset(d["children_spec_hashes_set"])
        return cls(**d)


@dataclass
class ArchivedSubtree:
    """A deleted subtree, restorable via ``add_nodes`` with the same spec."""
    archive_id: str
    deleted_at_iteration: int
    root_spec: str
    root_spec_hash: str
    bundles: Dict[str, Dict]
    tree_snapshot: Dict[str, Dict]


# ---------------------------------------------------------------------------
# CacheState — the harness's mutable cache store
# ---------------------------------------------------------------------------
@dataclass
class CacheState:
    """Holds every cache the harness maintains."""
    bundles: Dict[str, NodeBundle] = field(default_factory=dict)
    v_proof_iter_cache: Dict[str, VProofIterCache] = field(default_factory=dict)
    leakage_cache: Dict[str, LeakageCache] = field(default_factory=dict)
    derivability_cache: Dict[str, DerivabilityCache] = field(default_factory=dict)
    deleted_archive: Dict[str, ArchivedSubtree] = field(default_factory=dict)

    @property
    def archived_subtree_count(self) -> int:
        return len(self.deleted_archive)

    # ------------------------------------------------------------------
    # Bundle accessors
    # ------------------------------------------------------------------
    def get_bundle(self, node: Node) -> Optional[NodeBundle]:
        return self.bundles.get(spec_hash(node.spec))

    def put_bundle(self, b: NodeBundle) -> None:
        self.bundles[b.spec_hash] = b

    def has_bundle(self, node: Node) -> bool:
        return spec_hash(node.spec) in self.bundles

    # ------------------------------------------------------------------
    # Gate cache status (valid / stale / missing)
    # ------------------------------------------------------------------
    def expected_compose_key(self, tree: DecompositionTree,
                             internal_node_id: str) -> Tuple[str, Tuple[str, ...]]:
        """Expected (P_spec_hash, ordered children_spec_hashes) for the current
        tree state at ``internal_node_id``."""
        p = tree.get(internal_node_id)
        return (
            spec_hash(p.spec),
            tuple(spec_hash(tree.get(cid).spec) for cid in p.children_ids),
        )

    def _ordered_status(self, tree: DecompositionTree, internal_node_id: str,
                        cache: Dict, key_extract) -> str:
        if internal_node_id not in cache:
            return "missing"
        cached = cache[internal_node_id]
        return "valid" if key_extract(cached, tree, internal_node_id) else "stale"

    def v_proof_iter_status(self, tree: DecompositionTree,
                            internal_node_id: str) -> str:
        def match(cached: VProofIterCache, t, nid):
            ep_hash, ec_hashes = self.expected_compose_key(t, nid)
            return (cached.parent_spec_hash == ep_hash
                    and cached.children_spec_hashes_ordered == ec_hashes)
        return self._ordered_status(tree, internal_node_id,
                                    self.v_proof_iter_cache, match)

    def _set_status(self, tree: DecompositionTree, internal_node_id: str,
                    cache: Dict, get_set) -> str:
        if internal_node_id not in cache:
            return "missing"
        cached = cache[internal_node_id]
        p = tree.get(internal_node_id)
        expected_p = spec_hash(p.spec)
        expected_set = frozenset(spec_hash(tree.get(cid).spec) for cid in p.children_ids)
        if cached.parent_spec_hash != expected_p:
            return "stale"
        if get_set(cached) != expected_set:
            return "stale"
        return "valid"

    def leakage_status(self, tree: DecompositionTree, internal_node_id: str) -> str:
        return self._set_status(tree, internal_node_id,
                                self.leakage_cache,
                                lambda c: c.children_spec_hashes_set)

    def derivability_status(self, tree: DecompositionTree,
                            internal_node_id: str) -> str:
        return self._set_status(tree, internal_node_id,
                                self.derivability_cache,
                                lambda c: c.children_spec_hashes_set)

    # ------------------------------------------------------------------
    # Rename-aware cache migration
    # ------------------------------------------------------------------
    def rename_caches(self, old_to_new: Dict[str, str]) -> None:
        """When tree node ids are renamed (because of insert/delete renumbering),
        the v_proof_iter / leakage / derivability caches keyed on node_id need
        to follow."""
        for cache_attr in ("v_proof_iter_cache", "leakage_cache", "derivability_cache"):
            cache = getattr(self, cache_attr)
            new_cache = {old_to_new.get(old_id, old_id): val for old_id, val in cache.items()}
            setattr(self, cache_attr, new_cache)

    # ------------------------------------------------------------------
    # Subtree archive
    # ------------------------------------------------------------------
    def archive_subtree(self, tree: DecompositionTree, root_node_id: str,
                        archive_id: str,
                        deleted_at_iteration: int) -> ArchivedSubtree:
        """Snapshot a subtree (called BEFORE removing it from the tree)."""
        snapshot: Dict[str, Dict] = {}
        bundles_snapshot: Dict[str, Dict] = {}
        stack = [root_node_id]
        while stack:
            cur = stack.pop()
            node = tree.get(cur)
            snapshot[cur] = node.to_dict()
            sh = spec_hash(node.spec)
            if sh in self.bundles:
                bundles_snapshot[sh] = self.bundles[sh].to_dict()
            stack.extend(node.children_ids)
        root_node = tree.get(root_node_id)
        archive = ArchivedSubtree(
            archive_id=archive_id,
            deleted_at_iteration=deleted_at_iteration,
            root_spec=root_node.spec,
            root_spec_hash=spec_hash(root_node.spec),
            bundles=bundles_snapshot,
            tree_snapshot=snapshot,
        )
        self.deleted_archive[archive_id] = archive
        return archive

    def find_archived_by_spec(self, spec: str) -> Optional[ArchivedSubtree]:
        sh = spec_hash(spec)
        for a in self.deleted_archive.values():
            if a.root_spec_hash == sh:
                return a
        return None

    # ------------------------------------------------------------------
    # decomposition_stale flag lifecycle
    # ------------------------------------------------------------------
    def set_decomp_stale_on_subtree(self, tree: DecompositionTree,
                                    internal_node_id: str) -> None:
        for d in tree.descendants(internal_node_id):
            tree.get(d).decomposition_stale = True

    def clear_decomp_stale_on_node(self, tree: DecompositionTree, node_id: str) -> None:
        if tree.has(node_id):
            tree.get(node_id).decomposition_stale = False

    def clear_decomp_stale_on_subtree(self, tree: DecompositionTree,
                                      internal_node_id: str) -> None:
        for d in tree.descendants(internal_node_id):
            tree.get(d).decomposition_stale = False

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict:
        return {
            "bundles": {k: v.to_dict() for k, v in self.bundles.items()},
            "v_proof_iter_cache": {k: v.to_dict() for k, v in self.v_proof_iter_cache.items()},
            "leakage_cache": {k: v.to_dict() for k, v in self.leakage_cache.items()},
            "derivability_cache": {k: v.to_dict() for k, v in self.derivability_cache.items()},
            "deleted_archive": {k: asdict(v) for k, v in self.deleted_archive.items()},
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CacheState":
        s = cls()
        s.bundles = {k: NodeBundle.from_dict(v) for k, v in d.get("bundles", {}).items()}
        s.v_proof_iter_cache = {
            k: VProofIterCache.from_dict(v) for k, v in d.get("v_proof_iter_cache", {}).items()
        }
        s.leakage_cache = {
            k: LeakageCache.from_dict(v) for k, v in d.get("leakage_cache", {}).items()
        }
        s.derivability_cache = {
            k: DerivabilityCache.from_dict(v) for k, v in d.get("derivability_cache", {}).items()
        }
        s.deleted_archive = {
            k: ArchivedSubtree(**v) for k, v in d.get("deleted_archive", {}).items()
        }
        return s

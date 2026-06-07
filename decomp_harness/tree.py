"""
Decomposition tree primitives — `Node` and `DecompositionTree`.

The harness operates on a rooted tree of coding sub-problems. The root is the
parent problem; internal nodes are sub-problems whose own decomposition lives
in their children; leaves are atomic sub-problems handed to the spec-class
solver. Every node's authoritative content is its spec; solutions, test banks,
and gate verdicts are computed downstream and live in the caching layer.

Node-id convention
------------------
* root        -> "root"
* child of N at 0-indexed position p -> "<N>.<p+1>"   (1-based suffix)
* example: root's children are "1", "2", ...; node "2"'s children are "2.1", "2.2", ...

This convention makes ids stable under leaf inserts, and unambiguous to parse.
The two helper functions ``child_id`` and ``parent_id_of`` are inverses on this
convention; ``DecompositionTree`` uses them throughout add/edit/delete.

Renumbering
-----------
Inserts and deletes at positions other than the tail force a renumber of the
affected siblings (and recursively their subtrees, since ids are path-based).
``DecompositionTree.last_renames`` exposes the {old_id: new_id} map produced by
the most recent mutation so that downstream caches keyed on node ids can be
rewritten.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple


ROOT_ID = "root"


def child_id(parent_id: str, position_zero_indexed: int) -> str:
    """Compute the node-id for a new child of ``parent_id`` at the given 0-indexed
    position. The returned id is parent_id with a 1-based suffix appended (or
    just the 1-based suffix when the parent is root)."""
    suffix = position_zero_indexed + 1
    if parent_id == ROOT_ID:
        return str(suffix)
    return f"{parent_id}.{suffix}"


def parent_id_of(node_id: str) -> Optional[str]:
    """Parent of a node by id. Root has no parent (returns ``None``)."""
    if node_id == ROOT_ID:
        return None
    if "." not in node_id:
        return ROOT_ID
    return node_id.rsplit(".", 1)[0]


def spec_hash(spec: str) -> str:
    """Stable 64-bit hash of a spec, used for session-wide memoization of
    Opus/A10 work that depends only on the spec text."""
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()[:16]


@dataclass
class Node:
    """One node of the decomposition tree.

    The ``spec`` field is authoritative content. ``agent_code`` is an optional
    short-circuit: when present, the harness uses it as the node's "passing
    solution" (skipping per-sub Opus sampling). A10 test generation still runs
    to validate the agent's code against the consensus test bank.
    """
    node_id: str
    spec: str
    children_ids: List[str] = field(default_factory=list)
    decomposition_stale: bool = False
    spec_set_at_iteration: int = 0
    agent_code: Optional[str] = None

    @property
    def is_root(self) -> bool:
        return self.node_id == ROOT_ID

    @property
    def is_leaf(self) -> bool:
        return len(self.children_ids) == 0

    @property
    def is_internal(self) -> bool:
        return not self.is_leaf

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Node":
        return cls(**d)


@dataclass
class DecompositionTree:
    """A decomposition tree, indexed by node-id. Always contains a root node.

    The mutation methods (``add_children``, ``edit_node_spec``, ``delete_children``)
    are the only legitimate way to change the tree shape; they maintain the
    node-id convention and populate ``last_renames`` so downstream caches can be
    invalidated correctly.
    """
    nodes: Dict[str, Node] = field(default_factory=dict)
    last_renames: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def with_root(cls, root_spec: str) -> "DecompositionTree":
        t = cls()
        t.nodes[ROOT_ID] = Node(node_id=ROOT_ID, spec=root_spec)
        return t

    @property
    def size(self) -> int:
        return len(self.nodes)

    @property
    def root(self) -> Node:
        return self.nodes[ROOT_ID]

    def get(self, node_id: str) -> Node:
        if node_id not in self.nodes:
            raise KeyError(f"Unknown node_id: {node_id!r}")
        return self.nodes[node_id]

    def has(self, node_id: str) -> bool:
        return node_id in self.nodes

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------
    def add_children(self, parent_id: str, children_specs, iteration: int) -> List[str]:
        """Insert children under ``parent_id``.

        Each entry of ``children_specs`` is ``(position, spec)`` or
        ``(position, spec, agent_code)``. Positions are 0-indexed; entries with
        ``position=None`` are appended after explicit positions are placed.

        Returns the new child ids in their final inserted order. Existing
        siblings whose positions shift are renamed; the rename map is exposed
        via ``self.last_renames`` so downstream caches can be migrated.
        """
        normalized: List[Tuple[Optional[int], str, Optional[str]]] = []
        for entry in children_specs:
            if len(entry) == 2:
                normalized.append((entry[0], entry[1], None))
            elif len(entry) == 3:
                normalized.append(entry)
            else:
                raise ValueError(f"Bad children entry shape: {entry}")

        parent = self.get(parent_id)
        explicit = sorted([t for t in normalized if t[0] is not None], key=lambda x: x[0])
        appended = [t for t in normalized if t[0] is None]

        # Build a placeholder list mixing existing-children ids with NEW_E/NEW_A markers.
        new_list = list(parent.children_ids)
        for pos, _spec, _code in explicit:
            insert_at = min(pos, len(new_list))
            new_list.insert(insert_at, f"<NEW_E_{pos}>")
        for i, _ in enumerate(appended):
            new_list.append(f"<NEW_A_{i}>")

        return self._renumber_and_insert(parent_id, new_list, explicit, appended, iteration)

    def edit_node_spec(self, node_id: str, new_spec: str, iteration: int) -> None:
        """Replace ``node_id``'s spec. Root spec is immutable."""
        node = self.get(node_id)
        if node.is_root:
            raise ValueError("Root spec is immutable.")
        node.spec = new_spec
        node.spec_set_at_iteration = iteration

    def delete_children(self, parent_id: str, child_ids: List[str]) -> List[Node]:
        """Remove children (and their entire subtrees) from ``parent_id``.

        Returns the removed subtree roots so the caller may archive them.
        Surviving siblings shift left and are renumbered; rename map is in
        ``self.last_renames``.
        """
        parent = self.get(parent_id)
        for cid in child_ids:
            if cid not in parent.children_ids:
                raise ValueError(f"{cid!r} is not a direct child of {parent_id!r}")

        removed_subtree_roots: List[Node] = []
        for cid in child_ids:
            removed_subtree_roots.append(self.nodes[cid])
            self._remove_subtree(cid)
        parent.children_ids = [c for c in parent.children_ids if c not in child_ids]

        # Renumber the survivors.
        renames: List[Tuple[str, str]] = []
        new_ordered: List[str] = []
        for new_pos, old_id in enumerate(parent.children_ids):
            new_id = child_id(parent_id, new_pos)
            if old_id != new_id:
                renames.append((old_id, new_id))
            new_ordered.append(new_id)

        self._apply_renames_via_tmp(renames)
        parent.children_ids = new_ordered
        self.last_renames = self._expand_renames(renames)
        return removed_subtree_roots

    # ------------------------------------------------------------------
    # Renumbering machinery (shared between add and delete)
    # ------------------------------------------------------------------
    def _renumber_and_insert(
        self,
        parent_id: str,
        mixed_list: List[str],
        explicit: List[Tuple[int, str, Optional[str]]],
        appended: List[Tuple[None, str, Optional[str]]],
        iteration: int,
    ) -> List[str]:
        """Implement add_children: rename existing siblings into their new
        slots first (via temporary prefixes to avoid collisions), then insert
        the new nodes into the now-empty target slots.
        """
        new_e_payloads = {f"<NEW_E_{pos}>": (spec, code) for pos, spec, code in explicit}
        new_a_payloads = {f"<NEW_A_{i}>": (t[1], t[2]) for i, t in enumerate(appended)}

        items: List[Tuple[str, object]] = []
        for token in mixed_list:
            if token.startswith("<NEW_E_"):
                items.append(("new", new_e_payloads[token]))
            elif token.startswith("<NEW_A_"):
                items.append(("new", new_a_payloads[token]))
            else:
                items.append(("existing", token))

        existing_renames: List[Tuple[str, str]] = []
        new_children_ids: List[str] = []
        for pos, (kind, payload) in enumerate(items):
            new_id = child_id(parent_id, pos)
            new_children_ids.append(new_id)
            if kind == "existing" and payload != new_id:
                existing_renames.append((payload, new_id))

        # Pass 1: move existing children via temporary prefixes (collision-safe).
        self._apply_renames_via_tmp(existing_renames)
        self.last_renames = self._expand_renames(existing_renames)

        # Pass 2: insert new nodes into the now-vacant slots.
        new_added_ids: List[str] = []
        for pos, (kind, payload) in enumerate(items):
            if kind != "existing":
                new_id = child_id(parent_id, pos)
                spec, agent_code = payload
                if new_id in self.nodes:
                    raise AssertionError(f"slot {new_id!r} unexpectedly occupied")
                self.nodes[new_id] = Node(
                    node_id=new_id,
                    spec=spec,
                    children_ids=[],
                    spec_set_at_iteration=iteration,
                    agent_code=agent_code,
                )
                new_added_ids.append(new_id)

        self.nodes[parent_id].children_ids = new_children_ids
        return new_added_ids

    def _apply_renames_via_tmp(self, renames: List[Tuple[str, str]]) -> None:
        """Apply rename pairs (old -> new) collision-safely via tmp prefixes."""
        tmp_pairs: List[Tuple[str, str]] = []
        for old_id, new_id in renames:
            tmp = f"__tmp__{old_id}__{new_id}"
            self._move_subtree(old_id, tmp)
            tmp_pairs.append((tmp, new_id))
        for tmp, new_id in tmp_pairs:
            self._move_subtree(tmp, new_id)

    def _move_subtree(self, src_root_id: str, dst_root_id: str) -> None:
        """Move an entire subtree to a new root id, rewriting descendant ids."""
        to_move: List[str] = []
        stack = [src_root_id]
        while stack:
            cur = stack.pop()
            to_move.append(cur)
            stack.extend(self.nodes[cur].children_ids)

        for old_id in to_move:
            if old_id == src_root_id:
                new_id = dst_root_id
            else:
                suffix = old_id[len(src_root_id) + 1:]
                new_id = f"{dst_root_id}.{suffix}" if dst_root_id != ROOT_ID else suffix

            node = self.nodes.pop(old_id)
            node.node_id = new_id
            renamed_children = []
            for c_old in node.children_ids:
                c_suffix = c_old[len(old_id) + 1:]
                c_new = f"{new_id}.{c_suffix}" if new_id != ROOT_ID else c_suffix
                renamed_children.append(c_new)
            node.children_ids = renamed_children
            self.nodes[new_id] = node

    def _remove_subtree(self, root_id: str) -> None:
        stack = [root_id]
        while stack:
            cur = stack.pop()
            stack.extend(self.nodes[cur].children_ids)
            del self.nodes[cur]

    def _expand_renames(self, renames: List[Tuple[str, str]]) -> Dict[str, str]:
        """Expand subtree-root renames into a full {old_descendant: new_descendant}
        map so cache invalidation is precise."""
        full: Dict[str, str] = {old: new for old, new in renames}
        for old_root, new_root in renames:
            old_prefix = old_root + "."
            new_prefix = new_root + "."
            for nid in self.nodes:
                if nid.startswith(new_prefix):
                    old_descendant = old_prefix + nid[len(new_prefix):]
                    if old_descendant != nid:
                        full[old_descendant] = nid
        return full

    # ------------------------------------------------------------------
    # Traversal
    # ------------------------------------------------------------------
    def descendants(self, node_id: str) -> List[str]:
        out: List[str] = []
        stack = list(self.get(node_id).children_ids)
        while stack:
            cur = stack.pop(0)
            out.append(cur)
            stack.extend(self.get(cur).children_ids)
        return out

    def ancestors(self, node_id: str) -> List[str]:
        out: List[str] = []
        cur = parent_id_of(node_id)
        while cur is not None:
            out.append(cur)
            cur = parent_id_of(cur)
        return list(reversed(out))

    def all_internal_node_ids(self) -> List[str]:
        return [nid for nid, n in self.nodes.items() if n.is_internal]

    def all_leaf_node_ids(self) -> List[str]:
        return [nid for nid, n in self.nodes.items() if n.is_leaf]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict:
        return {nid: n.to_dict() for nid, n in self.nodes.items()}

    @classmethod
    def from_dict(cls, d: Dict) -> "DecompositionTree":
        t = cls()
        for nid, nd in d.items():
            t.nodes[nid] = Node.from_dict(nd)
        return t

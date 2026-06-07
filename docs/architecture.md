# Architecture notes

This file collects design decisions worth flagging for anyone reading the
code cold. The five-gate sequence is described in the README; this document
focuses on the parts that are harder to derive from the gate definitions
alone.

## The cache key rule

Every cached gate verdict carries a content-addressed key derived from the
specs of the node and its direct children:

* `NodeBundle`        — keyed on `spec_hash(node.spec)` alone (no children
  involved; a leaf's bundle is reusable across trees).
* `VProofIterCache`   — keyed on `(spec_hash(P.spec),
  tuple(spec_hash(c.spec) for c in P.children))`. The compose verdict
  depends on the ordered children's specs because the compose context is
  order-sensitive.
* `LeakageCache`      — keyed on `(spec_hash(P.spec),
  frozenset(spec_hash(c.spec) for c in P.children))`. Order doesn't change
  the spec-only leakage check.
* `DerivabilityCache` — same key as `LeakageCache`.

A cached verdict is **valid** iff its stored key matches the current tree's
recomputed key for that node. The status is `stale` if the key doesn't match
and `missing` if no entry exists. Stale entries are not deleted; the
evaluator just bypasses them and rewrites on the next call.

## The one-level-up invalidation rule

`add_nodes(P, ...)`:
* P's `VProofIterCache`, `LeakageCache`, `DerivabilityCache` become stale
  (children's ordered/unordered spec sets changed).
* Other nodes' verdicts are untouched.

`edit_nodes(P, {C: new_spec})`:
* C's `NodeBundle` will be recomputed (spec_hash changed).
* C's own `VProofIterCache`, `LeakageCache`, `DerivabilityCache` become
  stale (C is a parent in those caches and its spec changed).
* P's three caches become stale (C is a child).
* Other nodes untouched.

`delete_nodes(P, [C])`:
* The deleted subtree is archived into `CacheState.deleted_archive`,
  restorable by re-adding a node with the same spec.
* P's three caches become stale.
* Surviving siblings shift positions; their node ids are renamed and
  `CacheState.rename_caches` migrates their verdicts in place.

## Node-id renaming

Node ids encode the path from root (`"root"` → `"1"` → `"1.2"`), so inserting
or deleting at a non-tail position forces a renumber of every later sibling
*and recursively* their subtrees. `DecompositionTree._apply_renames_via_tmp`
implements this collision-safely:

1. Move every renamed subtree to a temporary prefix (`__tmp__<old>__<new>`).
2. Then move each tmp prefix to its final destination.

This handles in-place collisions (e.g. swapping siblings A and B) and the
"new node lands in a slot that an existing node hasn't been renamed out of
yet" pattern.

`DecompositionTree.last_renames` exposes the `{old_id: new_id}` map (expanded
to include every descendant rename) after each mutation, so the cache layer's
`rename_caches` can rewrite its `node_id`-keyed caches in one pass.

## The infra-retry pattern

Every spec-class solver call goes through `_solver_attempts_with_retry`
(`decomp_harness.evaluator`). If *every* one of the K attempts returns with
an error field (transient network / vLLM restart / gateway hiccup), the
harness sleeps 90s and retries once. This is sized to ride through a single
vLLM cold-restart cleanly (~120-180s for the spec-class FP8 weights to load).
The retry is per-call, so isolated errors among the K attempts don't trigger
it.

## Session lock

`Workspace.session_lock()` takes an `fcntl LOCK_EX` on `.session.lock` under
the session's workspace root. This is the only thing preventing concurrent
`emit_move` calls (e.g. from an orphan process and a fresh runner picking up
the same session) from clobbering each other's `state.json` writes. The lock
holder writes its pid and start timestamp to `.session.lock.owner` while held
so an external diagnostic can identify the holder if `emit_move` hangs.

## `delegate_subtree` semantics

`delegate_subtree(P, C)` spawns a sub-agent rooted at C. The sub-agent's
session id contains `__sub_` as a substring; `state.is_subagent` checks this.
Sub-agents differ from top-level sessions in three ways:

1. Their root spec is C's spec, not the original parent's. The harness driver
   passes only C's spec when spawning the sub-agent's first session.
2. Their compose gate uses A10 tests at the root (since the original parent
   problem's gold tests are not available — the point is that the sub-agent
   should not see them).
3. They run with a smaller iteration budget than top-level sessions (encoded
   as `SUBAGENT_MAX_*` constants in `state.py`).

On a sub-agent's successful commit, the harness driver merges the committed
subtree into the calling session's tree under C. On failure (no commit before
budget exhausted), C remains a leaf in the calling session's tree.

"""
Gate evaluation — the five validity gates that guard every commit attempt.

Per §3.7 a commit is accepted only when all five gates pass:

1. **Per-sub validity** (:func:`run_per_sub_validity`)
   Every node has a passing solution against its A10 test bank. The solution
   is either supplied directly by the agent (``Node.agent_code``) or sampled
   via K=3 standalone Opus attempts.

2. **Internal-node compose** (:func:`run_compose_at`)
   At every internal node P, the spec-class solver passes P's tests on at
   least one of K=16 attempts when given the children's verified solutions
   as compose context.

3. **Anti-leakage** (:func:`run_leakage_at`)
   At every internal node P, the spec-class solver fails *all* K=32
   spec-only attempts (P's spec + the children's specs, no solutions).

4. **Spec-derivability** (:func:`run_derivability_at`)
   At every internal node P, the gold-blind Opus 4.6 judge rates the
   decomposition >= 5.0 / 10 across N=5 samples.

5. **End-to-end compose** (:func:`run_end_to_end`)
   The spec-class solver alone (no agent or Opus solutions) solves every
   node in the committed tree using only its own K=32 attempts at each node.

Each gate writes its full per-attempt traces to the workspace and records a
verdict in :class:`CacheState`. Re-evaluation after a non-commit move is
scoped to the affected parent via :func:`evaluate_locally_at`, reusing every
cache entry whose key still matches the current tree state.
"""
from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .caching import (
    CacheState, DerivabilityCache, LeakageCache, NodeBundle, VProofIterCache,
)
from .clients import a10 as a10_client
from .clients import eval as eval_client
from .clients import opus as opus_client
from .clients.qwen import (
    build_compose_messages, build_leakage_messages, build_standalone_messages,
    solver_attempts,
)
from .config import (
    K_END_TO_END, K_INTERNAL_NODE_COMPOSE, K_LEAKAGE, K_PER_SUB_OPUS,
)
from .derivability_judge import judge_derivability
from .state import GameState
from .tree import Node, ROOT_ID, spec_hash


log = logging.getLogger("decomp_harness.evaluator")


A10_THIN_THRESHOLD = 5


# ===========================================================================
# Gate 1 — per-sub validity
# ===========================================================================
def run_per_sub_validity(state: GameState, node_id: str,
                         use_gold_tests: bool = False) -> NodeBundle:
    """Ensure ``node_id`` has a fresh ``NodeBundle`` with ``v_qc`` set.

    Steps:

    * If the spec is unchanged and the bundle is cached, return it.
    * Otherwise, generate the A10 test bank for the spec.
    * Source K=3 candidate solutions: either the agent's ``Node.agent_code``
      or K=3 standalone Opus samples.
    * Evaluate each candidate against the test bank (A10 for non-root nodes,
      gold tests for the root).
    * Record ``v_qc=1`` iff at least one candidate passes; persist.
    """
    node = state.tree.get(node_id)
    cached = state.cache.get_bundle(node)
    if cached is not None and cached.v_qc is not None and not _consensus_advanced(state, node_id, cached):
        return cached

    a10_tests, a10_meta, err = _generate_a10_or_skip(state, node_id, node.spec, use_gold_tests)
    if err is not None:
        bundle = NodeBundle(
            spec=node.spec, spec_hash=spec_hash(node.spec),
            a10_tests=[], a10_meta=a10_meta,
            opus_attempts=[], v_qc=0, passing_solution=None,
            computed_at_iteration=state.total_iterations,
            error=err,
        )
        state.cache.put_bundle(bundle)
        return bundle

    candidates = _gather_candidate_codes(state, node)
    eval_fn = _make_test_eval_fn(state, node_id, a10_tests, use_gold_tests)

    with concurrent.futures.ThreadPoolExecutor(max_workers=K_PER_SUB_OPUS) as ex:
        evaluated = list(ex.map(lambda c: _evaluate_candidate(c, eval_fn), candidates))

    passing = next((c for c in evaluated if (c.get("test_result") or {}).get("accepted")), None)
    bundle = NodeBundle(
        spec=node.spec, spec_hash=spec_hash(node.spec),
        a10_tests=a10_tests, a10_meta=a10_meta,
        opus_attempts=evaluated,
        v_qc=1 if passing is not None else 0,
        passing_solution=passing,
        computed_at_iteration=state.total_iterations,
        a10_consensus_mtime=_consensus_mtime(state, node_id) if not use_gold_tests else None,
    )
    state.cache.put_bundle(bundle)

    ws = state.workspace
    for c in evaluated:
        ws.write_json(ws.opus_attempt_json(node_id, c["k"]), c)
    return bundle


# ===========================================================================
# Gate 2 — internal-node compose
# ===========================================================================
def run_compose_at(state: GameState, internal_node_id: str,
                   token: str) -> VProofIterCache:
    """Internal-node compose gate at ``internal_node_id``.

    Spec-class solver, ``K=16`` attempts, with the children's passing
    solutions in the compose context (left-to-right order). Tests are the parent's A10
    test bank (or gold tests at the top-level root). Records pass-rate +
    full per-attempt traces."""
    P = state.tree.get(internal_node_id)
    _require_internal(P, "run_compose_at")

    children = _gather_children_context(state, P)
    if children is None:
        return _compose_failure(state, internal_node_id,
                                "one or more children have v_qc != 1")

    messages = build_compose_messages(P.spec, children)
    log.info(f"compose at {internal_node_id}: K={K_INTERNAL_NODE_COMPOSE}")
    attempts = _solver_attempts_with_retry(state, messages, K_INTERNAL_NODE_COMPOSE,
                                           token=token, slot=internal_node_id,
                                           persist_kind="compose")

    eval_fn = _compose_tests_eval_fn(state, P)
    if eval_fn is None:
        return _compose_failure(state, internal_node_id,
                                "P bundle missing or no A10 tests")

    evaluated = _parallel_eval_against_tests(attempts, eval_fn)
    cache = _make_compose_cache(state, internal_node_id, evaluated)
    state.cache.v_proof_iter_cache[internal_node_id] = cache
    if cache.pass_count > 0:
        state.cache.clear_decomp_stale_on_subtree(state.tree, internal_node_id)
    return cache


# ===========================================================================
# Gate 3 — anti-leakage
# ===========================================================================
def run_leakage_at(state: GameState, internal_node_id: str,
                   token: str) -> LeakageCache:
    """Anti-leakage gate at ``internal_node_id``.

    Spec-class solver, ``K=32`` spec-only attempts (P's spec + children's
    specs, no solutions). The gate REJECTS commit if any attempt passes —
    the children's specs encode the algorithm in prose.
    """
    P = state.tree.get(internal_node_id)
    _require_internal(P, "run_leakage_at")

    children_specs = [state.tree.get(cid).spec for cid in P.children_ids]
    messages = build_leakage_messages(P.spec, children_specs)

    log.info(f"leakage at {internal_node_id}: K={K_LEAKAGE}")
    attempts = _solver_attempts_with_retry(state, messages, K_LEAKAGE,
                                           token=token, slot=internal_node_id,
                                           persist_kind="leakage")

    eval_fn = _leakage_tests_eval_fn(state, P)
    evaluated = _parallel_eval_against_tests(attempts, eval_fn)

    expected_p_hash = spec_hash(P.spec)
    expected_set = frozenset(spec_hash(s) for s in children_specs)
    pass_count = sum(1 for a in evaluated if (a.get("test_result") or {}).get("accepted"))

    cache = LeakageCache(
        parent_spec_hash=expected_p_hash,
        children_spec_hashes_set=expected_set,
        pass_count=pass_count,
        total_attempts=K_LEAKAGE,
        attempts=evaluated,
        computed_at_iteration=state.total_iterations,
    )
    state.cache.leakage_cache[internal_node_id] = cache
    state.qwen_leakage_attempts += K_LEAKAGE
    return cache


# ===========================================================================
# Gate 4 — spec-derivability judge
# ===========================================================================
def run_derivability_at(state: GameState, internal_node_id: str,
                        token: str) -> DerivabilityCache:
    """Spec-derivability judge at ``internal_node_id``.

    Opus 4.6, N=5 samples, gold-blind (parent spec + child specs only, no
    solutions). Mean rating must clear threshold = 5.0/10.
    """
    P = state.tree.get(internal_node_id)
    _require_internal(P, "run_derivability_at")

    children_specs = [state.tree.get(cid).spec for cid in P.children_ids]
    expected_p_hash = spec_hash(P.spec)
    expected_set = frozenset(spec_hash(s) for s in children_specs)

    summary = judge_derivability(P.spec, children_specs)

    cache = DerivabilityCache(
        parent_spec_hash=expected_p_hash,
        children_spec_hashes_set=expected_set,
        mean_rating=summary.get("mean_rating") or 0.0,
        ratings=summary.get("ratings", []),
        generations=summary.get("generations", []),
        threshold=summary.get("threshold"),
        passed=bool(summary.get("passed")),
        computed_at_iteration=state.total_iterations,
        n_parse_failures=summary.get("n_parse_failures", 0),
    )
    state.cache.derivability_cache[internal_node_id] = cache

    state.workspace.write_json(
        state.workspace.derivability_judge_json(token, internal_node_id),
        summary,
    )
    return cache


# ===========================================================================
# Gate 5 — end-to-end compose
# ===========================================================================
def run_end_to_end(state: GameState, commit_token: str) -> Dict[str, Any]:
    """End-to-end gate: the spec-class solver alone solves every node in the
    committed tree using only its own K=32 attempts.

    Walked bottom-up so that compose-style attempts at internal nodes can use
    the solver's own (not Opus's) child solutions as compose context. Returns a dict
    summarising per-node pass counts and whether all nodes passed.
    """
    nodes_by_height = _group_nodes_by_height(state.tree)
    per_node_pass_count: Dict[str, int] = {}
    per_node_solutions: Dict[str, str] = {}

    for h in sorted(nodes_by_height.keys()):
        for node_id in nodes_by_height[h]:
            node = state.tree.get(node_id)
            if node.is_leaf:
                messages = build_standalone_messages(node.spec)
            else:
                children = [(state.tree.get(cid).spec, per_node_solutions.get(cid, ""))
                            for cid in node.children_ids]
                messages = build_compose_messages(node.spec, children)

            attempts = _solver_attempts_with_retry(
                state, messages, K_END_TO_END,
                token=commit_token, slot=node_id, persist_kind="recursive",
            )
            eval_fn = _node_tests_eval_fn(state, node)
            evaluated = _parallel_eval_against_tests(attempts, eval_fn)

            pass_count = sum(1 for a in evaluated
                             if (a.get("test_result") or {}).get("accepted"))
            per_node_pass_count[node_id] = pass_count
            if pass_count > 0:
                per_node_solutions[node_id] = next(
                    a["code"] for a in evaluated
                    if (a.get("test_result") or {}).get("accepted")
                )

    return {
        "per_node_pass_count": per_node_pass_count,
        "all_passed": all(c > 0 for c in per_node_pass_count.values()),
        "per_node_solutions": per_node_solutions,
    }


# ===========================================================================
# Commit sequencing
# ===========================================================================
def evaluate_commit(state: GameState, commit_idx: int) -> Dict[str, Any]:
    """Run all five gates in sequence. Returns ``{"committed": bool,
    "blockers": [...]}``; ``blockers`` is empty iff every gate passed."""
    commit_token = f"commit_{commit_idx:03d}"
    blockers: List[Dict[str, Any]] = []

    # Gate 1: every node has a passing solution.
    for node_id in state.tree.nodes:
        b = run_per_sub_validity(state, node_id,
                                  use_gold_tests=(node_id == ROOT_ID and not state.is_subagent))
        if b.v_qc != 1:
            blockers.append({"gate": "per_sub_validity", "node": node_id,
                             "reason": b.error or "no candidate passed A10 tests"})

    if blockers:
        return {"committed": False, "blockers": blockers}

    # Gates 2-4 at every internal node.
    for P_id in state.tree.all_internal_node_ids():
        compose = run_compose_at(state, P_id, commit_token)
        if compose.pass_count == 0:
            blockers.append({"gate": "compose", "node": P_id,
                             "reason": "0 / K passing in compose"})
            continue

        leak = run_leakage_at(state, P_id, commit_token)
        if leak.pass_count > 0:
            blockers.append({"gate": "leakage", "node": P_id,
                             "reason": f"{leak.pass_count} / {leak.total_attempts} "
                                       "spec-only attempts passed"})
            continue

        deriv = run_derivability_at(state, P_id, commit_token)
        if not deriv.passed:
            blockers.append({"gate": "derivability", "node": P_id,
                             "reason": f"mean rating {deriv.mean_rating:.2f} "
                                       f"< threshold {deriv.threshold}"})

    if blockers:
        return {"committed": False, "blockers": blockers}

    # Gate 5: end-to-end with the spec-class solver alone.
    e2e = run_end_to_end(state, commit_token)
    if not e2e["all_passed"]:
        failing = [n for n, c in e2e["per_node_pass_count"].items() if c == 0]
        blockers.append({"gate": "end_to_end", "node": failing[0] if failing else None,
                         "reason": f"{len(failing)} nodes failed at K={K_END_TO_END}",
                         "details": e2e["per_node_pass_count"]})

    return {
        "committed": not blockers,
        "blockers": blockers,
        "compose_results": {n: state.cache.v_proof_iter_cache.get(n)
                            for n in state.tree.all_internal_node_ids()},
        "end_to_end_results": {
            "per_node_pass_count": e2e["per_node_pass_count"],
            "k_per_node": K_END_TO_END,
            "all_passed": e2e["all_passed"],
        },
    }


# ===========================================================================
# Post-move local re-eval
# ===========================================================================
def evaluate_locally_at(state: GameState, parent_id: str,
                        move_idx: int) -> Dict[str, Any]:
    """Re-evaluate just the gates affected by a non-commit move at
    ``parent_id``. Reuses every cache entry whose key still matches the
    current tree state."""
    token = f"move_{move_idx:03d}"
    report: Dict[str, Any] = {"parent_id": parent_id, "token": token, "verdicts": {}}

    parent = state.tree.get(parent_id)
    if parent.is_leaf:
        report["note"] = "parent is now a leaf; nothing to evaluate"
        return report

    for cid in parent.children_ids:
        b = run_per_sub_validity(state, cid)
        report["verdicts"][f"sub:{cid}"] = {"v_qc": b.v_qc, "error": b.error}

    compose = run_compose_at(state, parent_id, token)
    report["verdicts"]["compose"] = {
        "pass_count": compose.pass_count, "total_attempts": compose.total_attempts,
    }
    return report


# ===========================================================================
# Internal helpers
# ===========================================================================
def _require_internal(node: Node, caller: str) -> None:
    if not node.is_internal:
        raise ValueError(f"{caller}: {node.node_id!r} is a leaf, not an internal node")


def _generate_a10_or_skip(state: GameState, node_id: str, spec: str,
                          use_gold_tests: bool
                          ) -> Tuple[List[Dict], Optional[Dict], Optional[str]]:
    if use_gold_tests:
        return [], None, None
    a10_out_dir = state.workspace.a10_tests_dir(node_id)
    summary = a10_client.generate_tests_for_spec(spec, a10_out_dir)
    state.a10_calls += 1
    if not summary["ok"]:
        return [], summary, summary.get("error") or "A10 returned thin consensus"
    return summary["tests"], summary, None


def _consensus_mtime(state: GameState, node_id: str) -> Optional[float]:
    p = state.workspace.a10_consensus_json(node_id)
    try:
        return p.stat().st_mtime if p.exists() else None
    except OSError:
        return None


def _consensus_advanced(state: GameState, node_id: str, b: NodeBundle) -> bool:
    """True iff on-disk consensus.json mtime is newer than the bundle's
    recorded ``a10_consensus_mtime``."""
    p = state.workspace.a10_consensus_json(node_id)
    if not p.exists():
        return False
    if b.a10_consensus_mtime is None:
        return b.v_qc == 0
    try:
        return p.stat().st_mtime > b.a10_consensus_mtime + 0.5
    except OSError:
        return False


def _gather_candidate_codes(state: GameState, node: Node) -> List[Dict[str, Any]]:
    """Return K=3 candidate solutions for ``node``, either from
    ``node.agent_code`` or by sampling Opus K=3."""
    if node.agent_code:
        codes = node.agent_code if isinstance(node.agent_code, list) else [node.agent_code]
        return [{
            "k": k, "status": "success", "code": code,
            "content": f"```python\n{code}\n```",
            "reasoning": "(agent-supplied)",
            "agent_provided": True,
            "error": None, "elapsed_s": 0.0,
        } for k, code in enumerate(codes)]

    return opus_client.opus_solve_standalone(node.spec, k=K_PER_SUB_OPUS)


def _make_test_eval_fn(state: GameState, node_id: str,
                       a10_tests: List[Dict],
                       use_gold_tests: bool) -> Callable[[str], Dict]:
    if use_gold_tests:
        return lambda code: eval_client.evaluate_against_tests(
            code, _gold_tests_for(state.tid),
        )
    return lambda code: eval_client.evaluate_against_tests(code, a10_tests)


def _gold_tests_for(_tid: str) -> List[Dict[str, str]]:
    """Override this in the harness driver to plug a real gold-tests loader.
    The default returns ``[]`` so unit tests can run without a fixture."""
    return []


def _evaluate_candidate(c: Dict[str, Any],
                        eval_fn: Callable[[str], Dict]) -> Dict[str, Any]:
    if c.get("status") != "success" or not c.get("code"):
        c["test_result"] = None
        return c
    c["test_result"] = eval_fn(c["code"])
    return c


def _gather_children_context(state: GameState, P: Node) -> Optional[List[Tuple[str, str]]]:
    """Return the children's ``(spec, passing_solution_code)`` pairs in
    left-to-right order, or ``None`` if any child lacks a passing solution."""
    children: List[Tuple[str, str]] = []
    for cid in P.children_ids:
        c_node = state.tree.get(cid)
        cb = state.cache.get_bundle(c_node)
        if cb is None or cb.v_qc != 1 or not cb.passing_solution:
            return None
        children.append((c_node.spec, cb.passing_solution["code"]))
    return children


def _solver_attempts_with_retry(state: GameState, messages: List[Dict],
                                k: int, token: str, slot: str,
                                persist_kind: str) -> List[Dict[str, Any]]:
    """Run K solver attempts; if every attempt errors (transient infra
    failure), sleep and retry once.

    ``persist_kind`` is one of:
      * ``"compose"``    — gate 2; written to ``qwen_attempts/<token>/<slot>/``
      * ``"leakage"``    — gate 3; written to ``qwen_leakage/<token>/<slot>/``
      * ``"recursive"``  — gate 5; written to ``qwen_recursive/<token>/<slot>/``
    """
    attempts = solver_attempts(messages, k=k)
    if persist_kind == "leakage":
        state.qwen_leakage_attempts += k
    else:
        state.qwen_attempts += k

    if all(a.get("error") for a in attempts):
        log.warning(f"{slot}: all K={k} attempts errored; sleeping 90s + retrying once")
        time.sleep(90)
        attempts = solver_attempts(messages, k=k)
        if persist_kind == "leakage":
            state.qwen_leakage_attempts += k
        else:
            state.qwen_attempts += k

    ws = state.workspace
    persisters = {
        "compose":   ws.qwen_attempt_json,
        "leakage":   ws.qwen_leakage_json,
        "recursive": ws.qwen_recursive_json,
    }
    persist = persisters[persist_kind]
    for a in attempts:
        ws.write_json(persist(token, slot, a["k"]), a)
    return attempts


def _compose_tests_eval_fn(state: GameState, P: Node) -> Optional[Callable[[str], Dict]]:
    bundle = state.cache.get_bundle(P)
    if P.node_id == ROOT_ID and not state.is_subagent:
        gold = _gold_tests_for(state.tid)
        return (lambda code: eval_client.evaluate_against_tests(code, gold)) if gold else None
    if bundle is None or not bundle.a10_tests:
        return None
    a10_tests = bundle.a10_tests
    return lambda code: eval_client.evaluate_against_tests(code, a10_tests)


def _leakage_tests_eval_fn(state: GameState, P: Node) -> Callable[[str], Dict]:
    if P.node_id == ROOT_ID and not state.is_subagent:
        gold = _gold_tests_for(state.tid)
        return lambda code: eval_client.evaluate_against_tests(code, gold)
    a10_tests = (state.cache.get_bundle(P).a10_tests if state.cache.get_bundle(P) else []) or []
    return lambda code: eval_client.evaluate_against_tests(code, a10_tests)


def _node_tests_eval_fn(state: GameState, node: Node) -> Callable[[str], Dict]:
    if node.node_id == ROOT_ID and not state.is_subagent:
        gold = _gold_tests_for(state.tid)
        return lambda code: eval_client.evaluate_against_tests(code, gold)
    bundle = state.cache.get_bundle(node)
    a10_tests = (bundle.a10_tests if bundle else []) or []
    return lambda code: eval_client.evaluate_against_tests(code, a10_tests)


def _parallel_eval_against_tests(attempts: List[Dict[str, Any]],
                                 eval_fn: Callable[[str], Dict],
                                 max_workers: int = 16) -> List[Dict[str, Any]]:
    """Run ``eval_fn`` on each attempt's code in parallel. Skips attempts
    that errored or produced no code."""
    def _run_one(a: Dict[str, Any]) -> Dict[str, Any]:
        if a.get("error") or not a.get("code"):
            a["test_result"] = None
        else:
            a["test_result"] = eval_fn(a["code"])
        return a

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(_run_one, attempts))


def _make_compose_cache(state: GameState, internal_node_id: str,
                        evaluated: List[Dict[str, Any]]) -> VProofIterCache:
    p_hash, child_hashes = state.cache.expected_compose_key(state.tree, internal_node_id)
    pass_count = sum(1 for a in evaluated if (a.get("test_result") or {}).get("accepted"))
    most_common = _most_common_failure([a.get("test_result") for a in evaluated])
    return VProofIterCache(
        parent_spec_hash=p_hash,
        children_spec_hashes_ordered=child_hashes,
        pass_rate=pass_count / max(1, len(evaluated)),
        pass_count=pass_count,
        total_attempts=len(evaluated),
        attempts=evaluated,
        most_common_failure=most_common,
        computed_at_iteration=state.total_iterations,
    )


def _compose_failure(state: GameState, internal_node_id: str,
                     reason: str) -> VProofIterCache:
    log.warning(f"compose at {internal_node_id} aborted: {reason}")
    p_hash, child_hashes = state.cache.expected_compose_key(state.tree, internal_node_id)
    cache = VProofIterCache(
        parent_spec_hash=p_hash,
        children_spec_hashes_ordered=child_hashes,
        pass_rate=0.0, pass_count=0,
        total_attempts=0, attempts=[],
        most_common_failure=reason,
        computed_at_iteration=state.total_iterations,
    )
    state.cache.v_proof_iter_cache[internal_node_id] = cache
    return cache


def _most_common_failure(test_results: List[Optional[Dict]]) -> Optional[str]:
    from collections import Counter
    reasons = [tr.get("failure_reason") for tr in test_results
               if tr is not None and not tr.get("accepted") and tr.get("failure_reason")]
    if not reasons:
        return None
    return Counter(reasons).most_common(1)[0][0]


def _group_nodes_by_height(tree) -> Dict[int, List[str]]:
    """Group node ids by tree height (leaves = 0). Used to walk bottom-up
    during the end-to-end gate."""
    height: Dict[str, int] = {}
    for nid, node in tree.nodes.items():
        if node.is_leaf:
            height[nid] = 0
    while len(height) < len(tree.nodes):
        for nid, node in tree.nodes.items():
            if nid in height:
                continue
            child_heights = [height.get(cid) for cid in node.children_ids]
            if all(h is not None for h in child_heights):
                height[nid] = 1 + max(child_heights)
    groups: Dict[int, List[str]] = {}
    for nid, h in height.items():
        groups.setdefault(h, []).append(nid)
    return groups


# Public convenience export.
evaluate_commit = evaluate_commit

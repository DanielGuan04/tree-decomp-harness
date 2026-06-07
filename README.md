# tree-decomp-harness

A move-based agentic harness for hierarchical problem decomposition. A Claude
Opus 4.6 agent plays a turn-based game over a tree of sub-problems; each turn
the agent emits one of five moves (`add`, `edit`, `delete`, `delegate`,
`commit`). A commit is accepted only when **all five validity gates** pass:

| # | Gate                        | What it checks |
|---|-----------------------------|----------------|
| 1 | Per-sub validity            | Every node has a passing solution against its A10 test bank |
| 2 | Internal-node compose       | Spec-class solver passes ≥1/16 with the children's solutions in the compose context |
| 3 | Anti-leakage                | Spec-class solver fails *all* K=32 spec-only attempts |
| 4 | Spec-derivability           | Gold-blind Opus judge rates the decomposition ≥ 5.0/10 (N=5) |
| 5 | End-to-end compose          | Spec-class solver alone solves every node at K=32 |

This is a clean reference implementation of the harness described in §3.7 and
§4.8 of:

> Daniel Guan, *Decomposition in Code Generation*, MEng thesis, MIT EECS, 2026.

Production runs in the thesis used additional cluster-scheduling and resume
infrastructure that is intentionally not part of this repo.

### 5-minute reading order

If you want to understand the whole repo quickly:

1. The architecture diagram below — who calls whom.
2. [`decomp_harness/config.py`](decomp_harness/config.py) (~115 lines) — every K value, model identifier, and locked sampling parameter in one place.
3. [`decomp_harness/prompts/seed.py`](decomp_harness/prompts/seed.py) — the exact prompt the agent reads at session start. The 5 gates and 5 moves are described there in the same language a reviewer reads here.
4. [`decomp_harness/evaluator.py`](decomp_harness/evaluator.py) (`evaluate_commit` + the five `run_*` functions) — the gate implementations, one function per gate.
5. [`decomp_harness/driver.py`](decomp_harness/driver.py) (`run_session`) — the turn loop + delegate-subtree recursion.
6. [`examples/cco_193_e/walkthrough.py`](examples/cco_193_e/walkthrough.py) — offline demo that runs `run_session` against fixtures with no API keys.

## Architecture

```
   ┌──────────────────┐
   │  Opus 4.6 agent  │   Claude Agent SDK (Claude Max) or Bedrock — see decomp_harness.agent
   └────────┬─────────┘
            │ assistant text (one JSON move per turn)
            ▼
   ┌──────────────────────────────────────────────┐
   │  decomp_harness.driver.run_session           │
   │   turn loop: agent.respond → emit_move →     │
   │   eval_report → next user turn. Recurses     │
   │   on delegate_subtree.                       │
   └─────────────┬────────────────────────────────┘
                 │
                 ▼
   ┌──────────────────────────────────────────────┐
   │  decomp_harness.tools.emit_move              │
   │   parse → apply → re-evaluate, under         │
   │   the per-session fcntl lock                 │
   └─────────────┬────────────────────────────────┘
                 │
                 ▼
   ┌──────────────────────────────────────────────┐
   │  decomp_harness.moves                        │
   │   one of: add_nodes / edit_nodes / delete /  │
   │   delegate_subtree / commit                  │
   └─────────────┬────────────────────────────────┘
                 │
                 ▼
   ┌──────────────────────────────────────────────┐
   │  decomp_harness.tree + caching               │
   │   tree mutation + node-id rename map +       │
   │   per-node + per-gate caches with key-stamps │
   └─────────────┬────────────────────────────────┘
                 │
                 ▼
   ┌──────────────────────────────────────────────┐
   │  decomp_harness.evaluator                    │
   │   • run_per_sub_validity      (gate 1)       │
   │   • run_compose_at            (gate 2)       │
   │   • run_leakage_at            (gate 3)       │
   │   • run_derivability_at       (gate 4)       │
   │   • run_end_to_end            (gate 5)       │
   │   • evaluate_commit           (sequence)     │
   └───┬───────┬───────┬───────┬──────────────────┘
       │       │       │       │
       ▼       ▼       ▼       ▼
     Opus    Qwen    A10    Sandbox
   (gate 1)(2,3,5)(per-sub)(every code execution)
   K=3    K=16,32,32 test bank
```

## What's in here

```
decomp_harness/
├── __init__.py
├── config.py                  thesis-aligned constants — every K, model, locked sampling param
├── tree.py                    Node + DecompositionTree; node-id convention; rename map
├── state.py                   GameState + IterationRecord; serialises for resume
├── moves.py                   parse + validate the 5 move types
├── caching.py                 NodeBundle + VProofIter + Leakage + Derivability caches
├── workspace.py               filesystem layout for one session; atomic state.json writes
├── evaluator.py               the 5 gate functions + evaluate_commit + post-move re-eval
├── derivability_judge.py      gate 4 (gold-blind Opus N=5 judge with R1-R4 red flags)
├── tools.py                   state-mutation API; emit_move is the only write path
├── agent.py                   Agent protocol + ClaudeAgentSDK / Bedrock / Scripted impls
├── driver.py                  run_session — turn loop + delegate_subtree recursion
├── clients/
│   ├── opus.py                Opus 4.6 wrapper (gate 1 K=3 sampling)
│   ├── qwen.py                spec-class solver client (gates 2/3/5 + compose-context injection)
│   ├── bedrock.py             Bedrock gateway client (Anthropic / converse / OpenAI-compat)
│   ├── a10.py                 TestGenBackend protocol + per-call dispatch
│   ├── a10_multimodel.py      MultiModelA10Backend — thesis-faithful §3.4 (default)
│   ├── a10_simple.py          ClaudeAgentA10Backend — single-call dev backend
│   ├── eval.py                sandboxed code execution + failure classification
│   └── _io_strip.py           strip stdin/stdout boilerplate from sub-solutions for compose context
└── prompts/
    ├── solver.py              system + compose-context prompts shown to the spec-class solver
    └── seed.py                SEED_PROMPT — the agent's system prompt
examples/cco_193_e/             offline walkthrough using run_session + ScriptedAgent
tests/                          57 unit tests on tree/state/moves/caching/driver/a10
docs/architecture.md            cache key rule, renaming, infra retry, sub-agent semantics
```

## Quick start

```bash
git clone <repo-url> tree-decomp-harness && cd tree-decomp-harness
pip install -e ".[dev]"

# Cached-fixture walkthrough (no API keys required)
python examples/cco_193_e/walkthrough.py

# Unit tests
pytest tests/
```

## Live run

The harness ships ready to run end-to-end. Set the environment knobs listed
below, plug in a Claude Max session or a Bedrock gateway for the agent, and
`run_session` will build a tree, evaluate every gate on real backends, and
return either a committed bank entry or a structured reason for termination.

The default A10 test-bank generator is :class:`MultiModelA10Backend` — the
thesis-faithful pipeline of §3.4: DeepSeek V3.2 + Kimi K2.5 + GPT-OSS 120B
in parallel through the Bedrock gateway, plus DeepSeek-generated inputs +
validator + checker, 3-way reference execution, consensus, and auto-retry
merge on thin banks. A lighter-weight alternative (:class:`ClaudeAgentA10Backend`)
that reuses the harness's agent for test-gen is available for development
without Bedrock credentials.

### Claude Max (Claude Agent SDK)

```bash
pip install -e ".[sdk]"   # adds claude-agent-sdk
```

```python
from decomp_harness import run_session, ClaudeAgentSDKAgent

result = run_session(
    tid="CCO-193_E",
    parent_spec="<the parent problem spec>",
    agent=ClaudeAgentSDKAgent(),   # uses ~/.claude credentials; no API key
    # MultiModelA10Backend (DeepSeek + Kimi + GPT-OSS via Bedrock) is the
    # auto-installed default. For dev runs without Bedrock, pass
    # a10_backend=ClaudeAgentA10Backend(agent=ClaudeAgentSDKAgent()).
)
```

### Bedrock gateway

```python
from decomp_harness import run_session, BedrockOpusAgent

result = run_session(
    tid="CCO-193_E",
    parent_spec="<spec>",
    agent=BedrockOpusAgent(),       # routes through DECOMP_BEDROCK_URL
)
```

### Inspecting the result

```python
if result["committed"]:
    bank_entry = result["tuple"]
    # bank_entry["tree"], bank_entry["solutions"],
    # bank_entry["compose_results"], bank_entry["end_to_end_results"], ...
else:
    print("session ended without commit:", result["reason"])
```

### Plug in your own agent

Implement the :class:`Agent` protocol —
``respond(system: str, messages: Sequence[Message]) -> str`` — for any other
backend (anthropic SDK, OpenRouter, local model, HTTP proxy). Sub-agents
spawned by ``delegate_subtree`` reuse whatever ``Agent`` you pass.

### Required environment for a live run

* the agent of your choice (above)
* `DECOMP_BEDROCK_URL` — Bedrock gateway URL. Required for the default
  :class:`MultiModelA10Backend` (routes DeepSeek V3.2 / Kimi K2.5 / GPT-OSS
  120B), for the Bedrock agent route, and for the gold-blind judge
* `DECOMP_QWEN_URLS` — comma-separated vLLM endpoints serving the spec-class
  solver (Qwen 3.6-35B-A3B-FP8 by default; gates 2, 3, 5 call these)
* `DECOMP_SANDBOX_URL` — SandboxFusion-compatible HTTP endpoint exposing
  ``/run_code`` (every code execution: generator runs, validators,
  references, solver attempts)
* `DECOMP_JUDGE_URL` (optional) — Anthropic-compatible endpoint for the
  gold-blind judge (gate 4). Defaults to the same Bedrock gateway

With those set, `run_session` runs end-to-end as described in §3.7 + §3.4:
the A10 backend generates per-sub test banks via the 3-model consensus
pipeline, Opus samples K=3 on every node for gate 1, the spec-class solver
runs at K=16 / 32 / 32 across gates 2 / 3 / 5, the gold-blind judge runs at
N=5 for gate 4, and the driver returns either a committed (parent, tree,
solutions) tuple or a structured reason for termination.

## Design notes

* **All mutations go through `emit_move`.** The agent emits a JSON move, the
  harness parses → validates → applies → re-evaluates the affected subtree
  under a session lock. There is no other write path.
* **Cache invalidation is one-level-up.** An `edit_nodes(P, {C: spec})` move
  invalidates C's bundle, C's own compose/leakage/derivability verdicts, and
  P's compose/leakage/derivability verdicts. Sibling-tree caches are
  preserved.
* **Renames are first-class.** Inserting a child at a non-tail position
  forces the siblings' node ids to shift. `DecompositionTree.last_renames`
  exposes the rename map after every mutation so `CacheState.rename_caches`
  can migrate cached verdicts in place.
* **Sessions are resumable.** `state.json` is rewritten atomically after every
  move; `moves.jsonl` is append-only. A crashed runner can be restarted with
  `tools.load_session(tid, session_id)`.
* **`delegate_subtree` spawns a parent-blind sub-agent.** A nested decomposition
  game is run on the delegated child's spec only — the sub-agent does not see
  the original parent's spec or gold solution. The committed subtree is
  merged back under the delegated child on success.

## License

MIT — see `LICENSE`.

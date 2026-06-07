# Examples

## `cco_193_e/walkthrough.py`

An offline walkthrough of the harness on a single problem (CodeContests-O
problem CCO-193_E, *"largest binary substring"*). The walkthrough:

1. Initialises a session with the parent spec.
2. Replays a pre-recorded sequence of Opus moves (an `add_nodes` followed by
   a `commit`).
3. Prints the resulting tree shape.
4. Renders the cached commit verdict — the per-gate verdicts that the
   harness would have produced.
5. Shows the committed (parent, tree, solutions) tuple structure.

The walkthrough requires no API keys and no external services. The cached
fixtures live in `fixtures/cco_193_e/`.

Run it directly:

```bash
python examples/cco_193_e/walkthrough.py
```

A live run replaces the cached commit verdict with real gate evaluations via
the Opus / Qwen / A10 / sandbox clients. See the top-level `README.md` for
the required environment variables.

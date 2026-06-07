"""
End-to-end walkthrough of the harness on a single problem.

This script drives the real harness loop (:func:`decomp_harness.driver.run_session`)
using a :class:`ScriptedAgent` that replays a pre-recorded sequence of moves.
No API keys are required: the per-sub-validity gate short-circuits with a
"no A10 backend" error so the run terminates cleanly after the first move,
and the cached commit verdict + bank entry illustrate what real gate output
looks like.

What this demonstrates:

1. ``run_session`` builds the seed prompt from the parent spec, opens a fresh
   workspace, and starts a turn loop.
2. Each turn, the driver passes the system prompt + chat history to the agent
   (here :class:`ScriptedAgent`) and parses the response via ``parse_move``.
3. ``emit_move`` mutates the tree, re-evaluates the affected parent's gates,
   and writes per-move artefacts to disk.
4. When the agent commits, the driver returns ``{"committed": True, "tuple":
   ...}``. The fixture below shows the structure of that tuple.

A live run replaces the ScriptedAgent with :class:`ClaudeAgentSDKAgent`
(Claude Max) or :class:`BedrockOpusAgent`, and installs real A10 / sandbox
backends — see the top-level ``README.md``.
"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
from pathlib import Path

THIS = Path(__file__).resolve().parent
ROOT = THIS.parent.parent
sys.path.insert(0, str(ROOT))

from decomp_harness import (                                    # noqa: E402
    ROOT_ID, ScriptedAgent, run_session,
)
from decomp_harness.clients.a10 import TestGenBackend, set_backend  # noqa: E402
from decomp_harness.prompts.seed import build_seed_prompt        # noqa: E402

logging.basicConfig(level=logging.WARNING)
FIXTURE_DIR = THIS.parent / "fixtures" / "cco_193_e"


class _OfflineA10Backend:
    """A10 backend that always returns ``ok=False`` without making any LLM
    or sandbox calls. Used by the offline walkthrough so the demo exercises
    the harness's gate-failure path without needing live credentials."""

    def run(self, spec, out_dir, time_limit=20.0, retry_threshold=5):
        import json
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "consensus.json").write_text(json.dumps({
            "test_cases": [], "n_tests": 0, "rerun_used": False,
            "backend": "_OfflineA10Backend",
            "error": "offline demo: no live A10 backend",
        }))
        return {
            "ok": False, "n_consensus_tests": 0,
            "active_models": [], "excluded_models": [],
            "rerun_used": False,
            "error": "offline demo: no live A10 backend",
            "elapsed_s": 0.0,
        }


def main() -> None:
    fixture = json.loads((FIXTURE_DIR / "problem.json").read_text())
    parent_spec = fixture["parent_spec"]

    section("Seed prompt the agent receives (first 600 chars)")
    print(build_seed_prompt(parent_spec)[:600] + "\n…")

    section("Driving the harness via run_session")
    set_backend(_OfflineA10Backend())   # offline-demo stub; live runs auto-install ClaudeAgentA10Backend

    moves = json.loads((FIXTURE_DIR / "moves.json").read_text())
    agent = ScriptedAgent(turns=moves)

    with tempfile.TemporaryDirectory(prefix="decomp_demo_") as tmp:
        try:
            result = run_session(
                tid=fixture["tid"],
                parent_spec=parent_spec,
                agent=agent,
                session_id="demo",
                base=Path(tmp),
            )
            print(f"  workspace base : {tmp}")
            print(f"  result         : committed={result.get('committed')}")
            if "reason" in result:
                print(f"  reason         : {result['reason']}")
        except StopIteration:
            # Scripted turns: add_nodes -> commit. The commit attempt blocks
            # because the offline A10 backend returns no consensus tests, so
            # gate 1 (per-sub validity) fails on every new node. A live run
            # would now see real gate verdicts; here the agent has no more
            # scripted turns to react with.
            print(f"  workspace base : {tmp}")
            print("  result         : ScriptedAgent ran out of turns")
            print("                   (gate 1 blocked commit because the offline")
            print("                    demo's A10 stub returned no test bank)")
            print("  in a live run, the agent would read the blockers and try")
            print("  a different decomposition.")

    section("Cached commit verdict (what real gates would produce)")
    verdict = json.loads((FIXTURE_DIR / "commit_verdict.json").read_text())
    for line in verdict["summary"]:
        print(f"  {line}")

    section("Committed (parent, tree, sub-solutions) tuple — bank entry shape")
    bank_entry = json.loads((FIXTURE_DIR / "bank_entry.json").read_text())
    print(f"  tid                       : {bank_entry['tid']}")
    print(f"  n_nodes                   : {bank_entry['n_nodes']}")
    print(f"  n_internal_nodes          : {bank_entry['n_internal']}")
    print(f"  compose pass / attempts   : "
          f"{bank_entry['compose_pass_count']} / {bank_entry['compose_total_attempts']}")
    print(f"  derivability mean         : {bank_entry['derivability_mean']:.2f} "
          f"(gate threshold = 5.0)")
    print(f"  end-to-end K              : {bank_entry['k_end_to_end']}")
    print(f"  end-to-end per node       : {bank_entry['end_to_end_per_node_pass_count']}")

    print()
    print("=" * 78)
    print("That's the data flow. Configure DECOMP_BEDROCK_URL / DECOMP_QWEN_URLS /")
    print("DECOMP_SANDBOX_URL + install an A10 backend + swap ScriptedAgent for")
    print("ClaudeAgentSDKAgent or BedrockOpusAgent to run live against real gates.")
    print("=" * 78)


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


if __name__ == "__main__":
    main()

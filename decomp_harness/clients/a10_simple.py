"""
:class:`ClaudeAgentA10Backend` — a single-call A10 test-bank generator.

Implements the :class:`decomp_harness.clients.a10.TestGenBackend` protocol
using one LLM call (through whatever :class:`Agent` you pass in) plus the
configured sandbox for validation. The backend asks the agent for two
artefacts at once:

1. a Python reference solution for the sub-problem;
2. ``n_target_tests`` test cases as ``(stdin, expected_stdout)`` pairs.

Each candidate test is validated by running the reference solution in the
sandbox and checking that its stdout matches the agent's stated expected
output. Tests where the reference disagrees with its own claimed output are
dropped. The surviving set becomes the sub-problem's test bank.

Trade-off vs the thesis-faithful 3-model consensus pipeline (§3.4): this is
~100× simpler and works against any single :class:`Agent`. It produces
slightly noisier banks because there is no cross-model agreement filter, but
it is more than sufficient for portfolio-scale demos and small-batch runs.
For thesis-faithful runs at scale, drop in a :class:`TestGenBackend` that
calls DeepSeek V3.2 + Kimi K2.5 + GPT-OSS 120B in parallel and merges.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..agent import Agent
from ..config import EVAL_TIMEOUT_SECONDS
from . import eval as eval_client

log = logging.getLogger(__name__)


DEFAULT_N_TARGET_TESTS = 12
DEFAULT_MAX_TESTS = 30
DEFAULT_MAX_GEN_RETRIES = 1


A10_SYSTEM_PROMPT = """\
You are a competitive-programming test-bank generator. You will be shown one
self-contained sub-problem spec, and you must produce two artefacts:

1. A Python reference solution that solves the spec correctly under the spec's
   stated constraints. The solution must read from stdin and write to stdout.

2. A set of test cases covering edge cases (minimal inputs, boundary
   conditions, constraint extremes) and normal cases. Each test case is a
   pair (stdin, expected_stdout) — what the program reads and what the
   reference solution should produce.

Your reference solution is the source of truth for expected outputs. If you
cannot solve the sub-problem, say so and produce zero tests.

Output format (strict):

```python
# Reference solution
<your complete python program>
```

```json
{
  "tests": [
    {"input": "<stdin>", "output": "<expected stdout>"},
    {"input": "<stdin>", "output": "<expected stdout>"}
  ]
}
```

Notes on formatting the JSON:
* ``input`` and ``output`` are strings. Embed newlines as ``\\n``.
* Match trailing whitespace exactly — including or omitting trailing newlines.
* No commentary outside the two code blocks.
"""


A10_USER_TEMPLATE = """\
Generate a reference solution and {n_target} test cases for the sub-problem
below.

Sub-problem spec:
=================
{spec}
=================
"""


# ---------------------------------------------------------------------------
# Backend implementation
# ---------------------------------------------------------------------------
@dataclass
class ClaudeAgentA10Backend:
    """A10 backend that uses one :class:`Agent` call plus sandbox validation.

    ``agent`` is invoked once per sub-problem. The reference solution is then
    re-run against each candidate test case in the sandbox; tests where the
    reference disagrees with its own claimed output are dropped from the
    consensus bank.
    """
    agent: Agent
    n_target_tests: int = DEFAULT_N_TARGET_TESTS
    max_tests: int = DEFAULT_MAX_TESTS
    max_gen_retries: int = DEFAULT_MAX_GEN_RETRIES

    # Internal: track how many sub-problems have been processed (useful for
    # callers that want to know whether the backend ever saw work).
    n_calls: int = field(default=0, init=False)

    def run(self, spec: str, out_dir: Path,
            time_limit: float = EVAL_TIMEOUT_SECONDS,
            retry_threshold: int = 5) -> Dict[str, Any]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.n_calls += 1
        t0 = time.time()

        reference_code = ""
        candidate_tests: List[Dict[str, str]] = []
        last_error: Optional[str] = None

        for attempt in range(self.max_gen_retries + 1):
            user_msg = A10_USER_TEMPLATE.format(
                n_target=self.n_target_tests, spec=spec.strip())
            response = self.agent.respond(
                system=A10_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            reference_code, candidate_tests, parse_err = _parse_response(response)
            if reference_code and candidate_tests:
                break
            last_error = parse_err or "agent produced no code or no tests"
            log.info(f"A10 generation attempt {attempt}: {last_error}")

        if not reference_code or not candidate_tests:
            return self._failure(out_dir, retry_threshold, t0,
                                 error=last_error or "no usable response")

        validated = self._validate(reference_code, candidate_tests, time_limit)
        validated = validated[: self.max_tests]

        ok = len(validated) > retry_threshold
        consensus_path = out_dir / "consensus.json"
        consensus_path.write_text(json.dumps({
            "test_cases": validated,
            "n_tests": len(validated),
            "rerun_used": False,
            "backend": "ClaudeAgentA10Backend",
        }, indent=2))

        return {
            "ok": ok,
            "n_consensus_tests": len(validated),
            "active_models": [type(self.agent).__name__],
            "excluded_models": [],
            "rerun_used": False,
            "elapsed_s": round(time.time() - t0, 1),
        }

    def _validate(self, reference_code: str,
                  candidates: List[Dict[str, str]],
                  time_limit: float) -> List[Dict[str, str]]:
        """Drop candidates whose expected output the reference doesn't reproduce."""
        kept: List[Dict[str, str]] = []
        for candidate in candidates:
            stdin = candidate.get("input", "")
            expected = candidate.get("output", "")
            verdict = eval_client.evaluate_against_tests(
                reference_code, [{"input": stdin, "output": expected}],
                time_limit=time_limit,
            )
            if verdict.get("accepted"):
                kept.append({"input": stdin, "output": expected})
        return kept

    def _failure(self, out_dir: Path, threshold: int, t0: float,
                 error: str) -> Dict[str, Any]:
        (out_dir / "consensus.json").write_text(json.dumps({
            "test_cases": [], "n_tests": 0,
            "rerun_used": False, "backend": "ClaudeAgentA10Backend",
            "error": error,
        }, indent=2))
        return {
            "ok": False,
            "n_consensus_tests": 0,
            "active_models": [type(self.agent).__name__],
            "excluded_models": [],
            "rerun_used": False,
            "error": error,
            "elapsed_s": round(time.time() - t0, 1),
        }


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)\n```",
                       re.DOTALL | re.IGNORECASE)


def _parse_response(response: str) -> tuple[str, List[Dict[str, str]], Optional[str]]:
    """Pull out the python reference solution and the test list from the
    agent's response.

    Each fenced block is classified by its language tag first (``python`` /
    ``py`` → code; ``json`` / ``JSON`` → tests). Untagged blocks fall back to
    content inspection: a block that parses as a JSON object becomes the
    tests, everything else becomes code.
    """
    if not response:
        return "", [], "empty response"

    blocks = _FENCE_RE.findall(response)
    if not blocks:
        return "", [], "no fenced code block found"

    reference_code = ""
    tests: List[Dict[str, str]] = []
    json_parse_err: Optional[str] = None

    for tag, body in blocks:
        tag_low = tag.lower()
        body_stripped = body.strip()

        is_json_block = (
            tag_low in ("json",)
            or (tag_low == "" and _parses_as_json_object(body_stripped))
        )

        if is_json_block and not tests:
            try:
                data = json.loads(body_stripped)
            except json.JSONDecodeError as e:
                json_parse_err = f"json decode: {e}"
                continue
            raw_tests = data.get("tests") if isinstance(data, dict) else None
            if isinstance(raw_tests, list):
                tests = _extract_test_pairs(raw_tests)
            continue

        if not reference_code and tag_low in ("python", "py", ""):
            reference_code = body_stripped

    parse_err: Optional[str] = None
    if not reference_code:
        parse_err = "no python reference solution found"
    if not tests:
        parse_err = json_parse_err or "no parseable test list found"
    return reference_code, tests, parse_err


def _extract_test_pairs(raw_tests: List[Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for entry in raw_tests:
        if not isinstance(entry, dict):
            continue
        stdin = entry.get("input")
        stdout = entry.get("output")
        if isinstance(stdin, str) and isinstance(stdout, str):
            out.append({"input": stdin, "output": stdout})
    return out


def _parses_as_json_object(s: str) -> bool:
    if not s.lstrip().startswith("{"):
        return False
    try:
        parsed = json.loads(s)
        return isinstance(parsed, dict)
    except json.JSONDecodeError:
        return False

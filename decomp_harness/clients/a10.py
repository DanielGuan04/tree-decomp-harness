"""
A10 multi-model execution-consensus test-generation pipeline.

A10 takes a sub-problem spec (the natural-language statement produced by the
decomposer) and returns a bank of consensus-validated ``(input, output)`` test
cases. The harness uses A10 to give every sub-problem its own private test
bank: per-sub validity (gate 1) and internal-node compose (gate 2) are
evaluated against this bank rather than against gold tests.

§3.4 describes the pipeline:

1. **Per-model generation.** Three Bedrock models — DeepSeek V3.2 (explicit
   tests, input-generator, validator, generated checker, reference solution),
   Kimi K2.5 (reference solution), and GPT-OSS 120B (reference solution) —
   run in parallel.
2. **Input collection.** Explicit DeepSeek inputs ∪ outputs of 30 input-generator
   runs (10 boundary, 10 random, 10 stress).
3. **Validation.** The DeepSeek validator filters out inputs that violate the
   spec's constraints.
4. **Reference execution.** Every validated input is run against the three
   reference solutions in a SandboxFusion sandbox under a 20-second limit. A
   reference solution that fails on every input is excluded from consensus;
   inputs survive iff every active reference solution agrees on the output
   (string equality, with the generated checker as fallback for multi-valid
   problems).
5. **Auto-retry on under-generation.** If the consensus bank has 5 or fewer
   tests, the pipeline re-runs and merges the resulting consensus banks.

The full implementation depends on a multi-model invocation gateway and a
sandboxed execution backend; the wrapper below abstracts those behind a thin
interface so the harness can be parameterised with a different test-gen
pipeline if needed.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol

from ..config import EVAL_TIMEOUT_SECONDS


log = logging.getLogger(__name__)


# Auto-retry threshold: A10 reruns if the consensus bank has this many or fewer tests.
DEFAULT_RETRY_THRESHOLD = 5


class TestGenBackend(Protocol):
    """The pluggable interface the A10 wrapper expects."""

    def run(self, spec: str, out_dir: Path,
            time_limit: float = EVAL_TIMEOUT_SECONDS,
            retry_threshold: int = DEFAULT_RETRY_THRESHOLD) -> Dict[str, Any]:
        """Run one round of the A10 pipeline. Writes ``consensus.json`` into
        ``out_dir`` with the validated test bank and returns a summary dict.
        """
        ...


# ---------------------------------------------------------------------------
# Default wrapper. ``backend`` is injected at module init time so tests and
# alternative implementations can swap it freely.
# ---------------------------------------------------------------------------
_backend: Optional[TestGenBackend] = None


def set_backend(backend: TestGenBackend) -> None:
    """Install the A10 backend the harness uses for every sub-problem."""
    global _backend
    _backend = backend


def generate_tests_for_spec(spec: str, out_dir: Path,
                            time_limit: float = EVAL_TIMEOUT_SECONDS,
                            retry_threshold: int = DEFAULT_RETRY_THRESHOLD,
                            ) -> Dict[str, Any]:
    """Run A10 against ``spec``, writing the consensus bank to
    ``out_dir / 'consensus.json'`` and returning a summary dict.

    Summary dict shape::

        {
            "ok": bool,                  # True iff n_consensus_tests > retry_threshold
            "n_consensus_tests": int,
            "active_models": [str, ...],
            "excluded_models": [str, ...],
            "tests": [{"input": str, "output": str}, ...],
            "rerun_used": bool,
            "error": Optional[str],
            "elapsed_s": float,
        }
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if _backend is None:
        return _failure(out_dir, retry_threshold,
                        "no A10 backend installed (call decomp_harness."
                        "clients.a10.set_backend(...) before running)",
                        t0)

    try:
        result = _backend.run(spec, out_dir,
                              time_limit=time_limit,
                              retry_threshold=retry_threshold)
    except Exception as e:
        return _failure(out_dir, retry_threshold, f"{type(e).__name__}: {e}", t0)

    n = result.get("n_consensus_tests", 0) or 0
    consensus_path = out_dir / "consensus.json"
    tests: List[Dict[str, str]] = []
    rerun_used = False
    if consensus_path.exists():
        try:
            cons = json.loads(consensus_path.read_text())
            tests = cons.get("test_cases", [])
            rerun_used = bool(cons.get("rerun_used", False))
        except Exception as e:
            return _failure(out_dir, retry_threshold,
                            f"failed to parse consensus.json: {e}", t0, n=n)

    ok = bool(result.get("ok", False)) and n > retry_threshold
    return {
        "ok": ok,
        "n_consensus_tests": n,
        "active_models": result.get("active_models", []),
        "excluded_models": result.get("excluded_models", []),
        "tests": tests,
        "rerun_used": rerun_used,
        "error": None if ok else f"thin consensus: {n} tests <= {retry_threshold} after retry",
        "elapsed_s": round(time.time() - t0, 1),
    }


def _failure(out_dir: Path, threshold: int, error: str,
             t0: float, n: int = 0) -> Dict[str, Any]:
    return {
        "ok": False,
        "n_consensus_tests": n,
        "active_models": [],
        "excluded_models": [],
        "tests": [],
        "rerun_used": False,
        "error": error,
        "elapsed_s": round(time.time() - t0, 1),
    }

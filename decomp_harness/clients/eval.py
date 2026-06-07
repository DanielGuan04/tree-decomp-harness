"""
Sandboxed code execution wrapper.

All gate verdicts that involve running candidate code (gates 1, 2, 3, 5) go
through this module. The default backend is a SandboxFusion-compatible HTTP
endpoint configured via the ``DECOMP_SANDBOX_URL`` environment variable; an
alternative backend can be installed via :func:`set_backend`.

The harness uses a flat 20-second wall-clock limit for every code execution,
matching the canonical evaluator used in the thesis (§3.6).
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Protocol, Tuple

import requests

from ..config import EVAL_TIMEOUT_SECONDS


log = logging.getLogger(__name__)


SANDBOX_URL = os.environ.get(
    "DECOMP_SANDBOX_URL",
    "http://localhost:8080",
)


class SandboxBackend(Protocol):
    """Pluggable backend for code execution."""

    def run_one(self, code: str, stdin: str,
                time_limit: float) -> Dict[str, Any]: ...


class HttpSandboxBackend:
    """Default backend: a SandboxFusion-compatible ``/run_code`` HTTP endpoint."""

    def __init__(self, url: str = SANDBOX_URL,
                 language: str = "python") -> None:
        self.url = url
        self.language = language

    def run_one(self, code: str, stdin: str,
                time_limit: float = EVAL_TIMEOUT_SECONDS) -> Dict[str, Any]:
        try:
            resp = requests.post(
                f"{self.url}/run_code",
                json={
                    "code": code,
                    "language": self.language,
                    "stdin": stdin,
                    "run_timeout": time_limit,
                },
                timeout=time_limit + 5,
            )
        except requests.RequestException as e:
            return {"status": "Error", "stdout": "", "stderr": f"network: {e}",
                    "return_code": -1, "elapsed_s": time_limit}
        if resp.status_code != 200:
            return {"status": "Error", "stdout": "",
                    "stderr": f"HTTP {resp.status_code}: {resp.text[:400]}",
                    "return_code": -1, "elapsed_s": time_limit}
        return _flatten_sandbox_response(resp.json())


def _flatten_sandbox_response(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise sandbox responses into ``{status, stdout, stderr, return_code}``.

    SandboxFusion-style endpoints (e.g. phantom) return the program's
    ``stdout``/``stderr``/``return_code`` nested under ``run_result``, with
    the outer ``status`` indicating whether the *API* call succeeded. Some
    other implementations return everything at top level. This helper
    accepts either shape.
    """
    if not isinstance(payload, dict):
        return {"status": "Error", "stdout": "",
                "stderr": "non-dict sandbox response", "return_code": -1}

    inner = payload.get("run_result")
    if isinstance(inner, dict):
        return {
            "status": inner.get("status") or payload.get("status") or "Unknown",
            "stdout": inner.get("stdout", ""),
            "stderr": inner.get("stderr", ""),
            "return_code": inner.get("return_code", 0),
            "elapsed_s": inner.get("execution_time"),
        }
    return payload


_backend: SandboxBackend = HttpSandboxBackend()


def set_backend(backend: SandboxBackend) -> None:
    global _backend
    _backend = backend


def run_in_sandbox(code: str, stdin: str = "",
                   time_limit: float = EVAL_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """Execute ``code`` with ``stdin`` in the configured sandbox and return
    the normalised execution result ``{status, stdout, stderr, return_code,
    elapsed_s}``. Used by gates and by the A10 backend for arbitrary code
    execution that isn't a test-against-expected-output verdict."""
    return _backend.run_one(code, stdin, time_limit)


# ---------------------------------------------------------------------------
# Failure taxonomy
# ---------------------------------------------------------------------------
def classify_failure(status: str, stderr: str, return_code: int) -> str:
    """Return one of: ``WA`` (wrong answer), ``TLE`` (time-limit exceeded),
    ``MLE`` (memory-limit exceeded), ``RTE`` (runtime exception)."""
    s = (status or "").lower()
    if "time limit" in s or "timed out" in s or "timeout" in s:
        return "TLE"
    if "memory" in s and "limit" in s:
        return "MLE"
    if return_code != 0 or (stderr and "traceback" in stderr.lower()):
        return "RTE"
    return "WA"


# ---------------------------------------------------------------------------
# Public eval entry points
# ---------------------------------------------------------------------------
def evaluate_against_tests(code: str,
                           tests: List[Dict[str, str]],
                           time_limit: float = EVAL_TIMEOUT_SECONDS,
                           ) -> Dict[str, Any]:
    """Run ``code`` against ``tests`` (each ``{"input": str, "output": str}``)
    and return an aggregate verdict. Stops at the first failure (early-exit
    matches the §3.6 evaluation convention).

    Returns::

        {
            "accepted": bool,
            "tests_passed": int,
            "tests_total": int,
            "failure_reason": Optional[str],   # WA / TLE / MLE / RTE / parse
            "first_failure_idx": Optional[int],
            "per_test": [ {idx, status, stdout, stderr, return_code}, ... ],
        }
    """
    if not code:
        return {"accepted": False, "tests_passed": 0,
                "tests_total": len(tests),
                "failure_reason": "empty code",
                "first_failure_idx": None, "per_test": []}

    per_test: List[Dict[str, Any]] = []
    for i, t in enumerate(tests):
        inp = t.get("input", "") if isinstance(t, dict) else t[0]
        exp = (t.get("output", "") if isinstance(t, dict) else t[1]).strip()
        result = _backend.run_one(code, inp, time_limit)
        actual = (result.get("stdout") or "").strip()
        per_test.append({
            "idx": i,
            "status": result.get("status"),
            "stdout": actual,
            "stderr": (result.get("stderr") or "")[:400],
            "return_code": result.get("return_code"),
        })
        if actual != exp:
            return {
                "accepted": False,
                "tests_passed": i,
                "tests_total": len(tests),
                "failure_reason": classify_failure(
                    result.get("status", ""), result.get("stderr", ""),
                    result.get("return_code", 0),
                ),
                "first_failure_idx": i,
                "per_test": per_test,
            }

    return {
        "accepted": True,
        "tests_passed": len(tests),
        "tests_total": len(tests),
        "failure_reason": None,
        "first_failure_idx": None,
        "per_test": per_test,
    }

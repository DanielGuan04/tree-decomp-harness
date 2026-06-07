"""
Opus 4.6 client for the per-sub validity gate (gate 1) and other Opus calls.

Every node gets ``K=3`` standalone Opus attempts at solving its spec; the
first attempt that passes the node's A10 test bank becomes the node's
``passing_solution``. The agent that drives the harness can also supply
candidate code via the ``code`` field on an ``add_nodes`` or ``edit_nodes``
move — in that case Opus K=3 is skipped and the agent-supplied code is
validated directly.

This module exposes a thin wrapper around an Anthropic-compatible bedrock
gateway. ``BEDROCK_URL`` and ``BEDROCK_MODEL`` are configurable via the
``DECOMP_BEDROCK_URL`` and ``DECOMP_BEDROCK_MODEL`` environment variables.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
import time
import traceback
from typing import Any, Dict, List

import requests

from ..config import OPUS_MODEL
from ..prompts.solver import (
    SOLVER_SYSTEM_PROMPT, SOLVER_USER_TEMPLATE, extract_python_block,
)

log = logging.getLogger(__name__)


#: Gateway root. The Anthropic Messages endpoint is at ``$BEDROCK_URL/bedrock/anthropic/opus``.
BEDROCK_URL = os.environ.get("DECOMP_BEDROCK_URL", "http://localhost:5777")
BEDROCK_OPUS_PATH = "/bedrock/anthropic/opus"
BEDROCK_MODEL = os.environ.get("DECOMP_BEDROCK_MODEL", OPUS_MODEL)

DEFAULT_MAX_TOKENS = 64_000
DEFAULT_THINKING_BUDGET = 48_000
DEFAULT_TIMEOUT_S = 1800.0


class BedrockError(RuntimeError):
    """Raised by ``call_opus`` on non-200 responses or network failures."""

    def __init__(self, error_class: str, error_message: str) -> None:
        super().__init__(f"{error_class}: {error_message}")
        self.error_class = error_class
        self.error_message = error_message


def call_opus(messages: List[Dict], system: str,
              max_tokens: int = DEFAULT_MAX_TOKENS,
              thinking_budget: int = DEFAULT_THINKING_BUDGET,
              timeout: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    """Single Opus 4.6 call via the configured Bedrock gateway.

    Returns the raw Anthropic-format response dict. ``thinking_budget`` enables
    extended thinking with the given budget in tokens; ``max_tokens`` caps the
    total output (thinking + text).
    """
    payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": messages,
        "system": system,
        "thinking": {"type": "enabled", "budget_tokens": thinking_budget},
    }
    url = f"{BEDROCK_URL.rstrip('/')}{BEDROCK_OPUS_PATH}"
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
    except requests.RequestException as e:
        raise BedrockError(type(e).__name__, str(e)) from e
    if resp.status_code != 200:
        raise BedrockError(f"HTTP_{resp.status_code}", resp.text[:500])
    return resp.json()


def extract_text(resp: Dict[str, Any]) -> str:
    """Concatenate all text-type content blocks from an Opus response."""
    if not isinstance(resp, dict):
        return ""
    return "".join(
        block.get("text", "")
        for block in resp.get("content", [])
        if isinstance(block, dict) and block.get("type") == "text"
    )


def extract_thinking(resp: Dict[str, Any]) -> str:
    """Concatenate all thinking-type content blocks from an Opus response."""
    if not isinstance(resp, dict):
        return ""
    return "\n\n".join(
        block.get("thinking", "") or block.get("text", "")
        for block in resp.get("content", [])
        if isinstance(block, dict) and block.get("type") == "thinking"
    )


def opus_solve_standalone(spec: str, k: int = 3,
                          max_tokens: int = DEFAULT_MAX_TOKENS,
                          thinking_budget: int = DEFAULT_THINKING_BUDGET,
                          timeout: float = DEFAULT_TIMEOUT_S) -> List[Dict[str, Any]]:
    """Run K independent standalone Opus attempts on a single spec. Each
    attempt is a fresh call with no compose context. Returns a list of K attempt
    dicts (sorted by ``k`` for determinism).

    Per-attempt dict shape:
    ``{k, status, reasoning, content, code, stop_reason, usage, error,
    elapsed_s}`` where ``status`` is one of
    ``{"success", "parse_fail", "api_error"}``.
    """
    user_msg = SOLVER_USER_TEMPLATE.format(spec=spec)
    messages = [{"role": "user", "content": user_msg}]

    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
        futures = [
            ex.submit(_one_attempt, i, messages, SOLVER_SYSTEM_PROMPT,
                      max_tokens, thinking_budget, timeout)
            for i in range(k)
        ]
        results = [f.result() for f in futures]
    results.sort(key=lambda d: d["k"])
    return results


def _one_attempt(k_idx: int, messages: List[Dict], system: str,
                 max_tokens: int, thinking_budget: int,
                 timeout: float) -> Dict[str, Any]:
    t0 = time.time()
    try:
        resp = call_opus(messages=messages, system=system,
                         max_tokens=max_tokens,
                         thinking_budget=thinking_budget, timeout=timeout)
    except BedrockError as e:
        return _error_attempt(k_idx, t0,
                              error=f"BedrockError {e.error_class}: {e.error_message}")
    except Exception as e:
        return _error_attempt(k_idx, t0,
                              error=f"{type(e).__name__}: {e}",
                              trace=traceback.format_exc()[:1000])

    text = extract_text(resp)
    reasoning = extract_thinking(resp)
    code = extract_python_block(text)
    usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
    status = "success" if code else "parse_fail"
    return {
        "k": k_idx, "status": status,
        "reasoning": reasoning, "content": text, "code": code,
        "stop_reason": resp.get("stop_reason"),
        "usage": {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        },
        "error": None if status == "success" else "no python block in completion",
        "elapsed_s": round(time.time() - t0, 1),
    }


def _error_attempt(k_idx: int, t0: float, error: str,
                   trace: str = "") -> Dict[str, Any]:
    return {
        "k": k_idx, "status": "api_error",
        "reasoning": "", "content": "", "code": "",
        "stop_reason": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
        "error": error,
        **({"trace": trace} if trace else {}),
        "elapsed_s": round(time.time() - t0, 1),
    }

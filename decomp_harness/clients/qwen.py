"""
Spec-class solver client.

The harness uses the spec-class solver (Qwen 3.6-35B-A3B-FP8 in §3.7) for
three gates:

* gate 2 (internal-node compose):  K=16 attempts with the children's solutions in the compose context
* gate 3 (anti-leakage):           K=32 spec-only attempts
* gate 5 (end-to-end compose):     K=32 attempts at each node of the committed tree

All three call paths go through the same vLLM endpoint pool with the locked
sampling configuration (``temperature=0.8``, ``top_p=0.95``, ``top_k=20``,
``thinking_token_budget=8192``). The endpoint pool is configurable via the
``DECOMP_QWEN_URLS`` environment variable (comma-separated OpenAI-compatible
``/v1/chat/completions`` endpoints).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, List, Tuple

import aiohttp

from ..config import LOCKED_SAMPLING, LOCKED_EXTRA_BODY, SPEC_CLASS_SOLVER
from ..prompts.solver import (
    SOLVER_SYSTEM_PROMPT,
    SOLVER_USER_TEMPLATE,
    SOLVER_COMPOSE_USER_REQUEST,
    SOLVER_COMPOSE_USER_REQUEST_ACK,
    extract_python_block,
)
from ._io_strip import prepare_for_compose

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Endpoint pool
# ---------------------------------------------------------------------------
_DEFAULT_URL_LIST = "http://localhost:4001"

#: Comma-separated list of vLLM endpoints. Round-robin per-attempt routing
#: keeps per-attempt traces reproducible.
SOLVER_URLS: List[str] = [
    u.strip()
    for u in os.environ.get("DECOMP_QWEN_URLS", _DEFAULT_URL_LIST).split(",")
    if u.strip()
]

SOLVER_MODEL: str = os.environ.get("DECOMP_QWEN_MODEL", SPEC_CLASS_SOLVER)

REQUEST_TIMEOUT_S: float = 7200.0
DEFAULT_RETRY_DELAYS: Tuple[float, ...] = (5.0, 15.0, 45.0, 90.0)


# ---------------------------------------------------------------------------
# Single attempt
# ---------------------------------------------------------------------------
async def _one_attempt(session: aiohttp.ClientSession, model: str,
                       base_url: str, messages: List[Dict],
                       max_retries: int = 4) -> Dict[str, Any]:
    """One ``/v1/chat/completions`` call with retry on transient errors.

    Retries on connection failures, HTTP 5xx, and timeouts. The retry sequence
    is 5+15+45+90 = 155s, sized to ride through a single vLLM restart cleanly.
    """
    payload = {"model": model, "messages": messages, **LOCKED_SAMPLING, **LOCKED_EXTRA_BODY}
    base = base_url if base_url.startswith(("http://", "https://")) else f"http://{base_url}"

    t0 = time.time()
    retry_history: List[Dict] = []

    async def _try_once() -> Dict[str, Any]:
        try:
            async with session.post(
                f"{base}/v1/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S),
            ) as resp:
                if resp.status != 200:
                    return {"_transient": resp.status >= 500,
                            "error": f"HTTP {resp.status}: {(await resp.text())[:300]}"}
                return {"_data": await resp.json()}
        except asyncio.TimeoutError:
            return {"_transient": True, "error": "timeout"}
        except aiohttp.ClientError as e:
            return {"_transient": True, "error": f"ClientError: {e}"}
        except Exception as e:
            return {"_transient": False, "error": f"{type(e).__name__}: {e}"}

    for attempt_idx in range(max_retries + 1):
        result = await _try_once()
        if "_data" in result:
            data = result["_data"]
            break
        retry_history.append({
            "attempt": attempt_idx,
            "elapsed_s_total": round(time.time() - t0, 1),
            "error": result.get("error"),
            "transient": result.get("_transient"),
        })
        if not result.get("_transient") or attempt_idx >= max_retries:
            return _error_record(result.get("error"), t0, retry_history)
        await asyncio.sleep(DEFAULT_RETRY_DELAYS[min(attempt_idx, len(DEFAULT_RETRY_DELAYS) - 1)])
    else:
        return _error_record("max_retries_exhausted", t0, retry_history)

    try:
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage", {})
        content = msg.get("content") or ""
        return {
            "content": content,
            "reasoning": msg.get("reasoning") or "",
            "code": extract_python_block(content),
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "error": None,
            "elapsed_s": round(time.time() - t0, 1),
        }
    except (KeyError, IndexError) as e:
        return {
            "content": "", "reasoning": "", "code": "",
            "finish_reason": None, "prompt_tokens": None, "completion_tokens": None,
            "error": f"parse: {e} — {json.dumps(data)[:300]}",
            "elapsed_s": round(time.time() - t0, 1),
        }


def _error_record(err: str, t0: float, history: List[Dict]) -> Dict[str, Any]:
    return {
        "content": "", "reasoning": "", "code": "",
        "finish_reason": None, "prompt_tokens": None, "completion_tokens": None,
        "error": err,
        "elapsed_s": round(time.time() - t0, 1),
        "retry_history": history,
    }


# ---------------------------------------------------------------------------
# K parallel attempts
# ---------------------------------------------------------------------------
async def _k_async(messages: List[Dict], k: int,
                   base_urls: List[str],
                   max_concurrent_per_endpoint: int = 16) -> List[Dict[str, Any]]:
    n_urls = max(1, len(base_urls))
    sems = [asyncio.Semaphore(max_concurrent_per_endpoint) for _ in range(n_urls)]

    async def _bound(idx: int) -> Dict[str, Any]:
        url_idx = idx % n_urls
        url = base_urls[url_idx]
        async with sems[url_idx]:
            connector = aiohttp.TCPConnector(limit=0)
            async with aiohttp.ClientSession(connector=connector) as session:
                r = await _one_attempt(session, SOLVER_MODEL, url, messages)
        r["k"] = idx
        r["endpoint_url"] = url
        return r

    return await asyncio.gather(*[_bound(i) for i in range(k)])


def solver_attempts(messages: List[Dict], k: int) -> List[Dict[str, Any]]:
    """Run ``k`` spec-class solver attempts concurrently across the endpoint
    pool. Returns a list of ``k`` attempt dicts (see :func:`_one_attempt`)."""
    return asyncio.run(_k_async(messages, k=k, base_urls=SOLVER_URLS))


# ---------------------------------------------------------------------------
# Message builders for each gate
# ---------------------------------------------------------------------------
def build_compose_messages(parent_spec: str,
                           children: List[Tuple[str, str]],
                           io_strip: bool = True) -> List[Dict]:
    """Build the chat for the internal-node compose gate.

    ``children`` is an ordered list of ``(sub_spec, sub_code)`` pairs in
    left-to-right order. When ``io_strip`` is true, each ``sub_code`` has its
    I/O scaffolding removed before being injected into the compose context.
    """
    if not children:
        return [
            {"role": "system", "content": SOLVER_SYSTEM_PROMPT},
            {"role": "user", "content": SOLVER_USER_TEMPLATE.format(spec=parent_spec)},
        ]

    system = SOLVER_SYSTEM_PROMPT
    if io_strip:
        system += (
            "\nNOTE: Each sub-problem solution shown later has had its I/O reading "
            "and printing scaffolding stripped — only the algorithmic logic is shown. "
            "Treat each as a verified utility you can call/inline; you write the I/O "
            "wrapper for the final task yourself."
        )

    messages: List[Dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": SOLVER_COMPOSE_USER_REQUEST},
        {"role": "assistant", "content": SOLVER_COMPOSE_USER_REQUEST_ACK},
    ]
    for i, (sub_spec, sub_code) in enumerate(children, start=1):
        code_to_show = prepare_for_compose(sub_code) if io_strip else sub_code
        messages.append({"role": "user",
                         "content": f"Sub-problem {i}:\n\n{sub_spec.strip()}"})
        messages.append({"role": "assistant",
                         "content": f"```python\n{code_to_show.strip()}\n```"})
    messages.append({"role": "user",
                     "content": SOLVER_USER_TEMPLATE.format(spec=parent_spec)})
    return messages


def build_leakage_messages(parent_spec: str, children_specs: List[str]) -> List[Dict]:
    """Build the chat for the anti-leakage gate. The solver is given the
    parent spec plus the concatenated child specs, with no sub-solutions."""
    children_block = "\n\n".join(
        f"Sub-problem {i}:\n{spec.strip()}"
        for i, spec in enumerate(children_specs, start=1)
    )
    user_content = (
        "You are given a parent task and its sub-problem specs. Solve the parent task.\n\n"
        f"Parent task:\n{parent_spec.strip()}\n\n"
        f"Sub-problem specs (no solutions provided):\n{children_block}\n\n"
        "Return exactly one complete Python program in a ```python block."
    )
    return [
        {"role": "system", "content": SOLVER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_standalone_messages(spec: str) -> List[Dict]:
    """Solve-from-scratch prompt for leaves in the end-to-end compose gate."""
    return [
        {"role": "system", "content": SOLVER_SYSTEM_PROMPT},
        {"role": "user", "content": SOLVER_USER_TEMPLATE.format(spec=spec)},
    ]

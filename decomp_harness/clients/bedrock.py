"""
Bedrock gateway client wrappers.

Routes requests to an Anthropic-compatible gateway (the one launched by
``scripts/exp1_bedrock_gateway.py`` in the thesis runs, or any equivalent
proxy that supports the same three URL shapes):

* ``/bedrock/anthropic/{opus,haiku}``  — Anthropic native Messages API
* ``/bedrock/converse/{deepseek,kimi}`` — Bedrock converse API
* ``/bedrock/openai/{gptoss}``         — Bedrock OpenAI-compatible Chat Completions

The gateway URL is configurable via the ``DECOMP_BEDROCK_URL`` environment
variable (defaults to ``http://localhost:5777``). Authentication is handled
by the gateway; this module just shapes request bodies and extracts text /
usage from responses.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import requests


GATEWAY_URL = os.environ.get("DECOMP_BEDROCK_URL", "http://localhost:5777")
log = logging.getLogger(__name__)


class BedrockError(RuntimeError):
    """Raised when the gateway returns a non-2xx response."""

    def __init__(self, error_class: str, error_message: str) -> None:
        super().__init__(f"{error_class}: {error_message}")
        self.error_class = error_class
        self.error_message = error_message


def _post(path: str, body: Dict, timeout: float = 900.0) -> Dict[str, Any]:
    url = f"{GATEWAY_URL}{path}"
    resp = requests.post(url, json=body, timeout=timeout)
    if resp.status_code == 200:
        return resp.json()
    try:
        err = resp.json()
    except Exception:
        err = {"raw": resp.text[:500]}
    gateway_error = err.get("gateway_error") or {}
    raise BedrockError(
        gateway_error.get("error_class", f"INFRA:http_{resp.status_code}"),
        gateway_error.get("error_message", str(err))[:500],
    )


# ---------------------------------------------------------------------------
# Anthropic (Opus, Haiku) — /bedrock/anthropic/{model}
# ---------------------------------------------------------------------------
def call_opus(messages: List[Dict], system: Optional[str] = None,
              max_tokens: int = 64_000,
              thinking_budget: int = 48_000,
              interleaved_beta: bool = True,
              timeout: float = 1800.0) -> Dict[str, Any]:
    """Claude Opus 4.6 via Bedrock. ``thinking_budget`` enables extended
    thinking; ``interleaved_beta`` opts into the interleaved-thinking-2025-05-14
    beta when available."""
    body: Dict[str, Any] = {
        "max_tokens": max_tokens,
        "messages": messages,
        "thinking": {"type": "enabled", "budget_tokens": thinking_budget},
    }
    if system:
        body["system"] = system
    if interleaved_beta:
        body["anthropic_beta"] = "interleaved-thinking-2025-05-14"
    return _post("/bedrock/anthropic/opus", body, timeout=timeout)


def call_haiku(messages: List[Dict], system: Optional[str] = None,
               max_tokens: int = 64_000,
               thinking_budget: int = 48_000,
               interleaved_beta: bool = True,
               timeout: float = 120.0) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "max_tokens": max_tokens,
        "messages": messages,
        "thinking": {"type": "enabled", "budget_tokens": thinking_budget},
    }
    if system:
        body["system"] = system
    if interleaved_beta:
        body["anthropic_beta"] = "interleaved-thinking-2025-05-14"
    return _post("/bedrock/anthropic/haiku", body, timeout=timeout)


def extract_anthropic_text(response: Dict) -> str:
    """Concatenate all text-type content blocks from an Anthropic response."""
    parts: List[str] = []
    for block in response.get("content", []):
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def anthropic_usage(response: Dict) -> Dict[str, int]:
    usage = response.get("usage", {}) or {}
    return {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
    }


# ---------------------------------------------------------------------------
# GPT-OSS — /bedrock/openai/{model}
# ---------------------------------------------------------------------------
def call_gptoss(messages: List[Dict], system: Optional[str] = None,
                max_tokens: int = 16_384,
                timeout: float = 180.0) -> Dict[str, Any]:
    """gpt-oss-120b via the Bedrock OpenAI-compatible endpoint.

    Per the model card, ``Reasoning: <level>`` is encoded *inside* the system
    prompt rather than as an API parameter; no temperature / top_p are sent.
    Pass the desired reasoning level (e.g. ``high``) at the top of the system
    prompt string.
    """
    chat_messages: List[Dict] = []
    if system:
        chat_messages.append({"role": "developer", "content": system})
    chat_messages.extend(messages)
    body = {"messages": chat_messages, "max_completion_tokens": max_tokens}
    return _post("/bedrock/openai/gptoss", body, timeout=timeout)


def extract_openai_text(response: Dict) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content", "") or ""


def openai_usage(response: Dict) -> Dict[str, int]:
    usage = response.get("usage", {}) or {}
    return {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
    }


# ---------------------------------------------------------------------------
# DeepSeek / Kimi — /bedrock/converse/{model}
# ---------------------------------------------------------------------------
def call_deepseek(messages: List[Dict], system: Optional[str] = None,
                  max_tokens: int = 65_535, thinking: bool = True,
                  timeout: float = 180.0) -> Dict[str, Any]:
    """DeepSeek V3.2 via the Bedrock converse API. ``thinking=True`` enables
    extended thinking which the §3.4 A10 pipeline relies on for test-gen
    quality."""
    return _converse("/bedrock/converse/deepseek", messages, system,
                     max_tokens, thinking, timeout)


def call_kimi(messages: List[Dict], system: Optional[str] = None,
              max_tokens: int = 252_000, thinking: bool = True,
              temperature: float = 1.0, top_p: float = 0.95,
              timeout: float = 90.0) -> Dict[str, Any]:
    """Kimi K2.5 via the Bedrock converse API. Defaults match what the
    dominant Kimi providers use with thinking enabled."""
    return _converse("/bedrock/converse/kimi", messages, system,
                     max_tokens, thinking, timeout,
                     extra_inference={"temperature": temperature, "topP": top_p})


def _converse(path: str, messages: List[Dict], system: Optional[str],
              max_tokens: int, thinking: bool, timeout: float,
              extra_inference: Optional[Dict] = None) -> Dict[str, Any]:
    inference: Dict[str, Any] = {"maxTokens": max_tokens}
    if extra_inference:
        inference.update(extra_inference)
    body: Dict[str, Any] = {
        "messages": [
            {"role": m["role"], "content": [{"text": m["content"]}]}
            for m in messages
        ],
        "inferenceConfig": inference,
    }
    if system:
        body["system"] = [{"text": system}]
    if thinking:
        body["additionalModelRequestFields"] = {"thinking": {"type": "enabled"}}
    return _post(path, body, timeout=timeout)


def extract_converse_text(response: Dict) -> str:
    """Pull text out of a Bedrock converse response (skip reasoningContent)."""
    message = (response.get("output", {}) or {}).get("message", {}) or {}
    parts: List[str] = []
    for block in message.get("content", []) or []:
        if "text" in block:
            parts.append(block["text"])
    return "".join(parts)


def converse_usage(response: Dict) -> Dict[str, int]:
    usage = response.get("usage", {}) or {}
    return {
        "input_tokens": usage.get("inputTokens", 0),
        "output_tokens": usage.get("outputTokens", 0),
    }

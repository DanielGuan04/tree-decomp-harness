"""
Harness configuration: model identifiers, sampling parameters, and per-gate
K values. Values follow §3.7 of the thesis.

Sampling configuration is locked: temperature 0.8, top_p 0.95, top_k 20,
thinking budget 8192 tokens. This applies to every Qwen call inside the
harness (gates 2, 3, 5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

#: Frontier decomposer (Bedrock).
OPUS_MODEL = "anthropic.claude-opus-4-6-v1"

#: Spec-class solver used inside every Qwen-touching gate.
#: §3.7: "the canonical small-solver pipeline ... Qwen 3.6-35B-A3B-FP8 ...".
SPEC_CLASS_SOLVER = "Qwen/Qwen3.6-35B-A3B-FP8"

#: A10 test-generation models. §3.4: "DeepSeek V3.2, Kimi K2.5, GPT-OSS 120B,
#: served via Amazon Bedrock."
A10_MODELS = (
    "deepseek-v3-2",
    "kimi-k2-5",
    "gpt-oss-120b",
)


# ---------------------------------------------------------------------------
# Locked sampling parameters
# ---------------------------------------------------------------------------

LOCKED_SAMPLING: Dict[str, float] = {
    "temperature": 0.8,
    "top_p": 0.95,
    "max_tokens": 16384,    # 8192 thinking + 8192 output
}

LOCKED_EXTRA_BODY: Dict[str, object] = {
    "top_k": 20,
    "chat_template_kwargs": {"enable_thinking": True},
    "thinking_token_budget": 8192,
}


# ---------------------------------------------------------------------------
# Per-gate K values
# ---------------------------------------------------------------------------

#: Gate 1 (per-sub validity). Opus K=3 samples per leaf.
K_PER_SUB_OPUS = 3

#: Gate 2 (internal-node compose). Qwen K=16 attempts with children's
#: Opus solutions in the compose context.
K_INTERNAL_NODE_COMPOSE = 16

#: Gate 3 (anti-leakage). Qwen K=32 spec-only attempts at every internal
#: node; the gate REJECTS if *any* attempt passes (i.e., "all 32 must fail").
K_LEAKAGE = 32

#: Gate 5 (end-to-end compose). The spec-class solver alone, K=32 attempts
#: at each node of the committed tree.
K_END_TO_END = 32


# ---------------------------------------------------------------------------
# Spec-derivability judge (gate 4)
# ---------------------------------------------------------------------------

#: §3.7 Gate 4: "The judge runs N=5 samples ... must clear a threshold (5.0)."
DERIVABILITY_N_SAMPLES = 5
DERIVABILITY_THRESHOLD = 5.0


# ---------------------------------------------------------------------------
# Tree topology
# ---------------------------------------------------------------------------

#: §3.7: "Tree size is capped at 50 nodes per problem."
MAX_TREE_SIZE = 50


# ---------------------------------------------------------------------------
# Evaluator runtime
# ---------------------------------------------------------------------------

#: CC-O canonical evaluator timeout for every code execution (sub-problems
#: and parent alike).
EVAL_TIMEOUT_SECONDS = 20.0


# ---------------------------------------------------------------------------
# Endpoints (overridable via env vars)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Endpoints:
    """OpenAI-compatible endpoints reached by the harness. Override via env
    when self-hosting vLLM or routing through a gateway."""
    qwen_url: str = "http://localhost:4001"
    bedrock_region: str = "us-east-1"

    @classmethod
    def from_env(cls) -> "Endpoints":
        import os
        return cls(
            qwen_url=os.environ.get("DECOMP_QWEN_URL", cls.qwen_url),
            bedrock_region=os.environ.get("AWS_REGION", cls.bedrock_region),
        )

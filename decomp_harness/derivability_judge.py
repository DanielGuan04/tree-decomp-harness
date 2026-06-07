"""
Spec-derivability LLM judge (gate 4).

Given parent_spec + child_specs (no gold solution), runs N=5 Opus 4.6 samples
in parallel. Each sample emits an integer 0-10 rating of whether a competent
decomposer working from the parent spec alone could plausibly propose these
sub-specs as primitives. The mean rating is compared against a threshold
(default 5.0); if the mean is below threshold, the decomposition fails the
gate and commit is blocked.

Why this gate exists
--------------------
The warm-start bank assembled by the harness is intended as training data for
a decomposer that should generalise to held-out problems. If sub-specs encode
information only available by seeing the gold solution, a model trained on
those examples learns "encode gold" rather than "decompose problems" — the
opposite of the desired behaviour. The judge rejects sub-specs that look
gold-derived even when they look superficially clean.

Red flags the judge enforces
----------------------------
* R1 — pseudocode / explicit construction recipe inside a sub-spec
* R2 — oddly-specific computational fragments unmotivated by the parent class
* R3 — gold-tied constants or bounds that don't follow from the parent spec
* R4 — sibling-problem surface change that mirrors the gold algorithm structure
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import statistics
from typing import Dict, List, Optional

import aiohttp

from .config import DERIVABILITY_N_SAMPLES, DERIVABILITY_THRESHOLD


log = logging.getLogger(__name__)


DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 4000

def _default_judge_url() -> str:
    """Compose the judge's Anthropic endpoint from ``DECOMP_JUDGE_URL`` (if it
    points at the full path) or the gateway root (``DECOMP_BEDROCK_URL``)."""
    explicit = os.environ.get("DECOMP_JUDGE_URL")
    if explicit:
        return explicit
    root = os.environ.get("DECOMP_BEDROCK_URL", "http://localhost:5777")
    return f"{root.rstrip('/')}/bedrock/anthropic/opus"


#: Default URL the gold-blind judge POSTs Anthropic-format requests to. The
#: judge is intentionally routed through its own endpoint rather than reusing
#: the agent's :class:`Agent` instance — gate 4's whole point is that the
#: judge sees only the parent + child specs, never the agent's chat history.
#: Override globally via ``DECOMP_JUDGE_URL`` or per-call via
#: :func:`judge_derivability(..., bedrock_url=...)`.
DEFAULT_BEDROCK_URL = _default_judge_url()


JUDGE_PROMPT = """You are an expert in algorithmic problem decomposition. Your job is to rate the SPEC DERIVABILITY of a tree decomposition: could a competent decomposer, working from the PARENT SPEC ALONE (no gold solution, no algorithm hints), naturally propose THESE EXACT SUB-SPECS as primitives to compose into a parent solution?

The point of derivability: warm-start examples for training a future decomposer. If the sub-specs encode information only available by SEEING the gold solution, then a trained decomposer learning from this example would learn to "encode gold" rather than "decompose problems" — exactly the opposite of what we want. So we must reject decompositions that look gold-derived even if they look superficially clean.

=== HIGH spec-derivability (rate 7-10) ===
Sub-specs are natural primitives that emerge from analyzing the parent problem class:
- Generic, reusable abstractions corresponding to standard algorithmic concepts (graph algorithms, number-theoretic primitives, data-structure operations, dynamic programming subproblems, etc.) — phrased as primitive operations rather than parent-specific constructs.
- Simplified or scaffolded variants of the parent that pose a genuine algorithmic question (graded difficulty).
- Sub-spec asks the implementer to FIND, COMPUTE, or DECIDE something subject to clean input/output constraints — the algorithm is left to be discovered by the implementer.

=== LOW spec-derivability (rate 0-2) — STRONG REJECT SIGNALS ===
Look for these RED FLAGS, any one of which should drive the rating to 0-2:

(R1) PSEUDOCODE / EXPLICIT CONSTRUCTION RECIPE inside the sub-spec.
  Pattern: the sub-spec, after defining inputs and outputs, then dictates the algorithm step-by-step using imperative language ("emit ...", "iterate ...", "the following construction: 1. ... 2. ...", "use this formula: ...").
  When the sub spec dictates the algorithm rather than the problem, the implementer transcribes a given recipe instead of deriving an algorithm. This is gold leakage by definition: the decomposer must have known the algorithm (i.e., seen gold) to write this sub.
  Even ONE such sub is sufficient to drive the rating to 0-2.

(R2) ODDLY-SPECIFIC COMPUTATIONAL FRAGMENTS that are unmotivated by the parent problem class.
  Pattern: the sub asks for a computation (often a small arithmetic / bitwise / number-theoretic operation) that has no obvious connection to the parent problem class on its own. Such a sub only makes sense if you already know the gold solution decomposes into this exact step.
  Test: imagine the sub-spec WITHOUT the parent. Could you reasonably guess what kind of parent problem this primitive serves? If the answer is "no, this is too specific / too odd to be a natural primitive", that is R2.

(R3) GOLD-TIED CONSTANTS or BOUNDS inside the sub-spec that don't follow naturally from the parent's stated constraints.
  Pattern: a sub introduces specific numeric bounds, base values, period sizes, or other constants that don't match anything in the parent spec but happen to match the gold algorithm's internal seeding/loop structure.

(R4) SIBLING-PROBLEM SURFACE CHANGE that preserves the gold algorithm structure.
  Pattern: the parent is about object class A; the sub asks the same kind of question about object class B, where A and B share algorithmic structure. The surface change is motivated by leakage-defense (making it harder for a downstream solver to pattern-match the parent), not by natural problem decomposition. A purely derivable decomposition would propose helper primitives, not a sibling problem on a parallel surface.

=== MEDIUM (rate 3-6) ===
- 3-4: significant gold-tied elements but not full pseudocode (e.g., R3-style gold-tied bounds, partial recipes).
- 5-6: borderline; some subs natural and some gold-tied. R4-style sibling problems typically land here when subs are otherwise clean.

=== Rating procedure ===

You must answer:

1. ANALYSIS: Walk through EACH sub-spec individually. For each sub, apply the R1-R4 red-flag checklist explicitly. Be specific about what's derivable vs gold-tied. If you identify any RED FLAG (R1-R4) in any sub, state it clearly with a short quote from the sub-spec, and rate accordingly low.

2. RATING: Give a single integer score 0-10. Be willing to give a 0 or 1 when red flags are clear. Do NOT give partial credit for "clean abstract framing" if a sub also contains a gold-derived recipe or formula fragment.

PARENT SPEC:
{parent_spec}

PROPOSED SUB-SPECS ({n_subs} subs):
{sub_block}

Now respond in this format exactly:

ANALYSIS:
<your analysis with explicit R1-R4 red-flag check per sub>

RATING: <integer 0-10>"""


def build_prompt(parent_spec: str, sub_specs: List[str]) -> str:
    sub_block = "\n\n".join(
        f"### Sub-spec {i+1}:\n{s.strip()}"
        for i, s in enumerate(sub_specs)
    )
    return JUDGE_PROMPT.format(
        parent_spec=parent_spec.strip(),
        n_subs=len(sub_specs),
        sub_block=sub_block,
    )


def parse_rating(text: str) -> Optional[int]:
    """Extract the integer rating after 'RATING:' (case insensitive)."""
    m = re.search(r"RATING\s*:\s*(\d+)", text, re.IGNORECASE)
    if m:
        try:
            v = int(m.group(1))
            if 0 <= v <= 10:
                return v
        except ValueError:
            pass
    for line in reversed(text.splitlines()):
        m2 = re.match(r"^\s*(\d{1,2})\s*$", line)
        if m2:
            v = int(m2.group(1))
            if 0 <= v <= 10:
                return v
    return None


async def _call_opus(session: aiohttp.ClientSession, prompt: str, i: int,
                     temperature: float, max_tokens: int,
                     bedrock_url: str) -> Dict:
    try:
        async with session.post(
            bedrock_url,
            json={
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=aiohttp.ClientTimeout(total=600),
        ) as resp:
            if resp.status != 200:
                txt = await resp.text()
                return {"i": i, "error": f"HTTP {resp.status}: {txt[:200]}"}
            data = await resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", [])
                       if b.get("type") == "text")
        return {"i": i, "text": text, "rating": parse_rating(text)}
    except Exception as e:
        return {"i": i, "error": f"{type(e).__name__}: {e}"}


async def _judge_async(parent_spec: str, sub_specs: List[str],
                       n_samples: int, temperature: float,
                       max_tokens: int, bedrock_url: str) -> List[Dict]:
    prompt = build_prompt(parent_spec, sub_specs)
    connector = aiohttp.TCPConnector(limit=20)
    async with aiohttp.ClientSession(connector=connector) as session:
        return await asyncio.gather(*[
            _call_opus(session, prompt, i, temperature, max_tokens, bedrock_url)
            for i in range(n_samples)
        ])


def judge_derivability(
    parent_spec: str,
    sub_specs: List[str],
    n_samples: int = DERIVABILITY_N_SAMPLES,
    threshold: float = DERIVABILITY_THRESHOLD,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    bedrock_url: str = DEFAULT_BEDROCK_URL,
) -> Dict:
    """Run N parallel Opus judge calls and return a summary dict.

    The returned dict has the keys: ``n_samples``, ``n_parsed``, ``ratings``,
    ``generations``, ``errors``, ``mean_rating``, ``median_rating``, ``stdev``,
    ``min_rating``, ``max_rating``, ``threshold``, ``passed``,
    ``n_parse_failures``. ``passed`` is ``True`` iff ``mean_rating >= threshold``.
    """
    if not sub_specs:
        return {
            "n_samples": 0, "n_parsed": 0, "ratings": [], "generations": [],
            "errors": [], "mean_rating": None, "median_rating": None,
            "stdev": 0.0, "min_rating": None, "max_rating": None,
            "threshold": threshold, "passed": None, "n_parse_failures": 0,
            "skipped_reason": "no sub_specs",
        }

    results = asyncio.run(_judge_async(
        parent_spec, sub_specs, n_samples, temperature, max_tokens, bedrock_url))

    ratings = [r["rating"] for r in results if r.get("rating") is not None]
    generations = [r.get("text", r.get("error", "") or "") for r in results]
    errors = [r.get("error") for r in results]
    n_parse_failures = sum(1 for r in results if r.get("rating") is None)

    summary = {
        "n_samples": n_samples,
        "n_parsed": len(ratings),
        "ratings": ratings,
        "generations": generations,
        "errors": errors,
        "mean_rating": statistics.fmean(ratings) if ratings else None,
        "median_rating": statistics.median(ratings) if ratings else None,
        "stdev": statistics.pstdev(ratings) if len(ratings) > 1 else 0.0,
        "min_rating": min(ratings) if ratings else None,
        "max_rating": max(ratings) if ratings else None,
        "threshold": threshold,
        "passed": (statistics.fmean(ratings) >= threshold) if ratings else None,
        "n_parse_failures": n_parse_failures,
    }
    log.info(
        f"derivability judge: n_samples={n_samples} n_parsed={len(ratings)} "
        f"ratings={ratings} mean={summary['mean_rating']} "
        f"threshold={threshold} passed={summary['passed']}"
    )
    return summary

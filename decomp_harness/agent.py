"""
Agent abstraction — what the driver expects on the LLM side.

The harness driver (``run_session``) calls one method on its agent every
turn: :meth:`Agent.respond`, given the session's seed prompt as the system
message and the current conversation as a list of messages. The agent
returns the assistant text for that turn — typically a brief reasoning
preamble followed by a single ```json move block.

Three implementations ship in this module:

* :class:`ClaudeAgentSDKAgent` — Claude Opus 4.6 routed through the
  Claude Agent SDK (Claude Max credentials, no API key required when run on a
  machine logged in to Claude Code).
* :class:`BedrockOpusAgent` — Claude Opus 4.6 routed through an
  Anthropic-compatible Bedrock gateway. Useful for cloud / scale deployments
  that need pooled regional capacity.
* :class:`ScriptedAgent` — fixture-driven: replays a pre-recorded sequence
  of moves. Used by the example walkthrough and by tests.

All three satisfy the :class:`Agent` protocol; the driver does not care which
is in use. Any other backend (anthropic SDK direct, local model, etc.) can
drop in by implementing ``respond``.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Sequence

from .clients import opus as opus_client


Message = dict  # {"role": "user" | "assistant", "content": str}


class Agent(Protocol):
    """Anything that produces one assistant turn given system + history."""

    def respond(self, system: str, messages: Sequence[Message]) -> str:
        """Return the assistant's text for the next turn."""
        ...


# ---------------------------------------------------------------------------
# Production: Opus 4.6 via the configured Bedrock gateway
# ---------------------------------------------------------------------------
@dataclass
class BedrockOpusAgent:
    """Opus 4.6 agent routed through the Bedrock gateway.

    Uses :func:`decomp_harness.clients.opus.call_opus` under the hood with
    extended thinking enabled. ``max_tokens`` and ``thinking_budget`` are
    sized for one decomposition-game turn (large enough for substantial
    reasoning, modest enough to keep latency reasonable).
    """
    max_tokens: int = opus_client.DEFAULT_MAX_TOKENS
    thinking_budget: int = opus_client.DEFAULT_THINKING_BUDGET
    timeout: float = opus_client.DEFAULT_TIMEOUT_S

    def respond(self, system: str, messages: Sequence[Message]) -> str:
        resp = opus_client.call_opus(
            messages=list(messages),
            system=system,
            max_tokens=self.max_tokens,
            thinking_budget=self.thinking_budget,
            timeout=self.timeout,
        )
        return opus_client.extract_text(resp)


# ---------------------------------------------------------------------------
# Production: Opus 4.6 via Claude Max through the Claude Agent SDK
# ---------------------------------------------------------------------------
@dataclass
class ClaudeAgentSDKAgent:
    """Opus 4.6 routed through the Claude Agent SDK.

    Uses Claude Max credentials (``~/.claude/.credentials.json``) automatically
    when run on a machine logged in to Claude Code. No API key required.
    Each ``respond`` call opens a one-shot SDK query (the harness manages the
    conversation history itself), so sessions are stateless on the SDK side.

    The ``model`` field defaults to ``"opus"`` which the SDK maps to the
    current Opus snapshot Claude Code uses (4.6 at the time of writing). Set
    ``cli_path`` if the ``claude`` binary is not on ``$PATH``.
    """
    model: str = "opus"
    # max_turns covers the agent's internal think → tool-use → final-answer
    # cycle for a single ``respond`` call. Bump higher than 1 because
    # extended-thinking blocks and any in-prompt tool calls each count as a
    # turn; a single substantive code-decomposition move can spend 3–5.
    max_turns: int = 8
    cli_path: Optional[str] = None
    max_thinking_tokens: Optional[int] = None

    def respond(self, system: str, messages: Sequence[Message]) -> str:
        return asyncio.run(self._query(system, messages))

    async def _query(self, system: str, messages: Sequence[Message]) -> str:
        # Import inside the method so the SDK is only required for users
        # who actually pick this agent (BedrockOpusAgent + ScriptedAgent work
        # without it).
        from claude_agent_sdk import (
            AssistantMessage, ClaudeAgentOptions, query as sdk_query,
        )

        # The SDK's query() is one-shot. The driver re-builds the per-turn
        # user message with all the context the agent needs (current tree,
        # latest eval report, session metrics), so the most recent user turn
        # carries enough state to continue. Sending only the latest user
        # turn is closer to how the original CLI-spawn runs worked, and
        # avoids confusing the model with synthetic conversation markers.
        prompt = _latest_user_turn(messages)
        options_kwargs: dict = {
            "model": self.model,
            "max_turns": self.max_turns,
            "system_prompt": system,
        }
        if self.cli_path is not None:
            options_kwargs["cli_path"] = self.cli_path
        if self.max_thinking_tokens is not None:
            options_kwargs["max_thinking_tokens"] = self.max_thinking_tokens
        options = ClaudeAgentOptions(**options_kwargs)

        parts: List[str] = []
        async for msg in sdk_query(prompt=prompt, options=options):
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    text = getattr(block, "text", None)
                    if isinstance(text, str):
                        parts.append(text)
        return "".join(parts)


def _latest_user_turn(messages: Sequence[Message]) -> str:
    """Extract the most recent user-role message; fallback prompt if none."""
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return "Issue your first move."


# ---------------------------------------------------------------------------
# Testing / demo: replay a fixed sequence of assistant turns
# ---------------------------------------------------------------------------
@dataclass
class ScriptedAgent:
    """Replay a pre-recorded sequence of assistant turns.

    Useful for fixture-driven walkthroughs and unit tests. Raises
    ``StopIteration`` if the driver tries to take more turns than the
    script provides.
    """
    turns: List[str] = field(default_factory=list)
    cursor: int = 0

    def respond(self, system: str, messages: Sequence[Message]) -> str:
        if self.cursor >= len(self.turns):
            raise StopIteration(
                f"ScriptedAgent exhausted after {self.cursor} turns; "
                "extend `turns` or finish the session."
            )
        turn = self.turns[self.cursor]
        self.cursor += 1
        return turn

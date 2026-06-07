"""
Solver prompt templates used by the spec-class solver inside the harness.

These are the prompts shown to the spec-class solver (Qwen 3.6-35B-A3B-FP8)
when evaluating the internal-node compose gate, the anti-leakage gate, and
the end-to-end compose gate.

At gate 2 and gate 5 the parent is solved with the children's verified
solutions injected as prior user/assistant turns before the parent task
(see :func:`decomp_harness.clients.qwen.build_compose_messages`). The
user-turn inspection request below frames those prior turns as reusable
primitives rather than alternative complete programs, pushing the solver
toward function reuse. This is *not* literature-style least-to-most
(LTM) prompting — siblings are not solved sequentially with cumulative
context. It is simply "children's solutions visible when composing the
parent".
"""
from __future__ import annotations

import re


SOLVER_SYSTEM_PROMPT = """\
You are an expert Python competitive-programming assistant.

Once you have a plan, commit to it and write code immediately.
Output only runnable Python code in a single ```python code block.
No explanation, no comments, no preamble — just code.
"""


SOLVER_USER_TEMPLATE = """\
Solve this Python coding task.

{spec}

Return exactly one complete Python program in a ```python block.
The program must read from standard input and write to standard output.
"""


SOLVER_COMPOSE_USER_REQUEST = """\
I'm going to show you several already-solved sub-problems with verified code, then a final coding task. Before answering the final task, you must perform this inspection step (as part of your final answer, NOT just internal reasoning):

1. For each Sub-problem N you've been shown, write ONE line of the form:
     Sub-problem N: given <inputs>, the assistant's code computes <output>
   Read the assistant's actual code (not just the spec) to fill in <output>; what the code computes can be more specific than what the spec says.

2. Then write ONE line of the form:
     Relevant: <comma-separated sub-numbers whose code you will reuse>; <one sentence on how you will reuse them>
   Or, if none apply:
     Relevant: none; <one sentence on why no prior sub helps>

You may copy code blocks verbatim from any sub marked Relevant (rename functions if needed to avoid collisions). Only AFTER producing the inspection lines do you write the final ```python program for the final task.

Reply briefly to confirm you understand the format, then I will show the sub-problems and the final task."""


SOLVER_COMPOSE_USER_REQUEST_ACK = """\
Understood. After seeing the sub-problems and the final task, I will:
1. Write one "Sub-problem N: given <inputs>, the assistant's code computes <output>" line per sub, reading the actual code.
2. Write one "Relevant: <list>; <reuse plan>" line (or "Relevant: none; <why>").
3. Only then output the final program in a single ```python block, copying any reusable sub code verbatim (renaming functions if needed)."""


_PY_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def extract_python_block(text: str) -> str:
    """Return the first triple-backtick Python code block in ``text``. Returns
    an empty string if no block is found (the harness records this as a
    parse failure for the attempt)."""
    if not text:
        return ""
    m = _PY_BLOCK_RE.search(text)
    return m.group(1) if m else ""

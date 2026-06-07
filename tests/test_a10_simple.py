"""Tests for ClaudeAgentA10Backend's response parser + sandbox-response flatten."""
from __future__ import annotations

from decomp_harness.clients.a10_simple import _parse_response
from decomp_harness.clients.eval import _flatten_sandbox_response


CANONICAL_RESPONSE = """\
```python
# Reference solution
import sys
n = int(input())
print(n * 2)
```

```json
{
  "tests": [
    {"input": "3\\n", "output": "6\\n"},
    {"input": "0\\n", "output": "0\\n"}
  ]
}
```
"""

REASONING_THEN_BLOCKS = """\
Let me think about this for a moment. The spec says... ok.

```python
# Reference solution
n = int(input())
print(n * 2)
```

A few representative inputs:

```json
{
  "tests": [
    {"input": "5\\n", "output": "10\\n"}
  ]
}
```

That should cover it.
"""

UNTAGGED_BLOCKS = """\
```
n = int(input())
print(n * 2)
```

```
{"tests": [{"input": "1\\n", "output": "2\\n"}]}
```
"""


def test_parser_handles_canonical_response():
    code, tests, err = _parse_response(CANONICAL_RESPONSE)
    assert err is None
    assert "n * 2" in code
    assert tests == [
        {"input": "3\n", "output": "6\n"},
        {"input": "0\n", "output": "0\n"},
    ]


def test_parser_handles_reasoning_then_blocks():
    code, tests, err = _parse_response(REASONING_THEN_BLOCKS)
    assert err is None
    assert "n * 2" in code
    assert tests == [{"input": "5\n", "output": "10\n"}]


def test_parser_handles_untagged_blocks_by_content():
    code, tests, err = _parse_response(UNTAGGED_BLOCKS)
    assert err is None
    assert "n * 2" in code
    assert tests == [{"input": "1\n", "output": "2\n"}]


def test_parser_reports_missing_code():
    response = '```json\n{"tests": [{"input": "x", "output": "y"}]}\n```'
    code, tests, err = _parse_response(response)
    assert code == ""
    assert tests == [{"input": "x", "output": "y"}]
    assert err and "reference solution" in err


def test_parser_reports_missing_tests():
    response = "```python\nprint(1)\n```"
    code, tests, err = _parse_response(response)
    assert code == "print(1)"
    assert tests == []
    assert err and "test list" in err


def test_flatten_handles_sandboxfusion_nesting():
    payload = {
        "status": "Success",
        "run_result": {
            "status": "Finished",
            "stdout": "hello\n",
            "stderr": "",
            "return_code": 0,
            "execution_time": 0.05,
        },
    }
    flat = _flatten_sandbox_response(payload)
    assert flat["stdout"] == "hello\n"
    assert flat["return_code"] == 0
    assert flat["status"] == "Finished"


def test_flatten_passes_through_flat_responses():
    payload = {"status": "Success", "stdout": "ok\n", "stderr": "", "return_code": 0}
    flat = _flatten_sandbox_response(payload)
    assert flat["stdout"] == "ok\n"

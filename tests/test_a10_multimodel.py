"""Tests for the thesis-faithful MultiModelA10Backend helpers.

These cover the pure-function parts of the §3.4 pipeline (response parsing,
output equality, consensus merge). The Bedrock-touching paths are not
exercised — they require live AWS creds and a running gateway; see the
top-level README for the env vars to set for a real run.
"""
from __future__ import annotations

from decomp_harness.clients.a10_multimodel import (
    GENERATOR_RUNS, MultiModelA10Backend,
    _check_output_equal, _extract_python_block, _merge_consensus,
    _parse_explicit_inputs,
)


def test_generator_runs_partitions_30_into_three_regimes():
    strategies = [s for _, s in GENERATOR_RUNS]
    assert len(GENERATOR_RUNS) == 30
    assert strategies.count("boundary") == 10
    assert strategies.count("random") == 10
    assert strategies.count("stress") == 10


def test_extract_python_block_handles_fenced():
    text = "Here is the solution:\n```python\nprint(42)\n```\nDone."
    assert _extract_python_block(text) == "print(42)"


def test_extract_python_block_handles_truncated_open_fence():
    text = "Look at this:\n```python\nprint(1)"
    assert "print(1)" in _extract_python_block(text)


def test_extract_python_block_returns_empty_when_no_fence():
    assert _extract_python_block("Just prose, no code") == ""


def test_parse_explicit_inputs_input_outside_block():
    text = (
        "Input:\n```\n3\n1 2 3\n```\n\nInput:\n```\n1\n42\n```"
    )
    inputs = _parse_explicit_inputs(text)
    assert inputs == ["3\n1 2 3", "1\n42"]


def test_parse_explicit_inputs_input_inside_block():
    text = (
        "Some explanation.\n```\nInput:\n5\n1 2 3 4 5\n```"
    )
    inputs = _parse_explicit_inputs(text)
    assert inputs == ["5\n1 2 3 4 5"]


def test_check_output_equal_is_whitespace_tolerant():
    assert _check_output_equal("42\n", "42")
    assert _check_output_equal("  hello world  ", "hello world")
    assert not _check_output_equal("42", "43")


def test_merge_consensus_unions_inputs():
    a = [{"input": "1", "output": "1"},
         {"input": "2", "output": "2"}]
    b = [{"input": "2", "output": "2"},
         {"input": "3", "output": "3"}]
    merged, n_conflicts = _merge_consensus(a, b)
    assert {(t["input"], t["output"]) for t in merged} == {
        ("1", "1"), ("2", "2"), ("3", "3"),
    }
    assert n_conflicts == 0


def test_merge_consensus_drops_conflicting_inputs():
    a = [{"input": "1", "output": "expected_a"}]
    b = [{"input": "1", "output": "expected_b"},
         {"input": "2", "output": "ok"}]
    merged, n_conflicts = _merge_consensus(a, b)
    assert {(t["input"], t["output"]) for t in merged} == {("2", "ok")}
    assert n_conflicts == 1


def test_agree_strict_match_returns_value():
    outputs = {"a": "42", "b": "42", "c": "42"}
    agreed = MultiModelA10Backend._agree(outputs, inp="x",
                                         checker_code="",
                                         time_limit=1.0)
    assert agreed == "42"


def test_agree_disagreeing_without_checker_returns_none():
    outputs = {"a": "42", "b": "43"}
    agreed = MultiModelA10Backend._agree(outputs, inp="x",
                                         checker_code="",
                                         time_limit=1.0)
    assert agreed is None

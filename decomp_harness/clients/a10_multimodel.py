"""
:class:`MultiModelA10Backend` — the thesis-faithful A10 test-generation pipeline.

Implements §3.4 of the thesis: per-sub-problem multi-model execution-consensus
test bank generation. Three Bedrock models run in parallel; their reference
solutions plus a DeepSeek-generated input pipeline are combined into a
consensus-validated test bank.

Stages (the artefacts named here all land under ``out_dir/``):

1. **Per-model generation.** Seven artefacts in parallel:

   * DeepSeek: explicit test inputs, an input-generator program, a validator,
     a generated checker, and a reference solution.
   * Kimi K2.5: a reference solution.
   * GPT-OSS 120B: a reference solution.

2. **Input collection.** DeepSeek's explicit inputs ∪ 30 input-generator runs
   (10 ``boundary``, 10 ``random``, 10 ``stress``).

3. **Validation.** DeepSeek's validator runs on every collected input; inputs
   the validator rejects are dropped.

4. **Reference execution.** The three reference solutions run against every
   validated input in the sandbox under the 20-second eval limit. Solutions
   that fail on every input are excluded from consensus.

5. **Consensus.** An input enters the bank only if all active solutions agree
   on its output, either by string equality or — for multi-answer problems —
   via the DeepSeek-generated checker.

6. **Auto-retry.** If the resulting bank has 5 or fewer tests, the pipeline
   runs again into a ``rerun/`` subdir and the two banks are merged by input
   string (conflicting expected outputs are dropped).

This is the version that produced the A10 ablation numbers in §4.2 and the
test banks used in §4.3, §4.5–§4.8.

For a lighter-weight A10 that works without a Bedrock gateway, see
:class:`decomp_harness.clients.a10_simple.ClaudeAgentA10Backend`.
"""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import EVAL_TIMEOUT_SECONDS
from . import bedrock
from . import eval as eval_client


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates (verbatim from §3.4 — DeepSeek owns the testgen scaffolding,
# Kimi and GPT-OSS only provide reference solutions).
# ---------------------------------------------------------------------------
DEEPSEEK_INPUT_GEN_USER_TEMPLATE = """\
Generate diverse test INPUTS for the following competitive programming problem.
Take your time and think carefully. Generate only inputs, no expected outputs.

{spec}

Generate as many test inputs as needed to thoroughly cover edge cases.
Each input must be valid according to the problem's constraints.
Cover small cases, large cases, boundary values, and tricky patterns.

Format each test input as a fenced code block starting with "Input:":

```
Input:
3
1 2 3
```

```
Input:
1
1000000000
```

```
Input:
5
1 1 1 1 1
```

Do not include expected outputs, solution code, or reasoning/explanation text.
"""


DEEPSEEK_GENERATOR_USER_TEMPLATE = """\
Write a Python program that generates ONE random test input for the following competitive programming problem.
The program should print exactly one test input to stdout.

{spec}

The generator should:
1. Take a random seed as sys.argv[1] for reproducibility.
2. Take a test strategy as sys.argv[2]: one of "boundary", "random", or "stress".
   - "boundary": generate small/edge-case inputs near minimum constraints
   - "random": generate random inputs at medium-to-large constraint sizes
   - "stress": generate maximum-constraint inputs designed to trigger worst-case time complexity
     (e.g., adversarial orderings, degenerate structures, worst-case graphs)
3. Generate a valid input that strictly follows the problem's input format and constraints.
4. Print the test input to stdout, nothing else.

Return exactly one complete Python program in a ```python block.

```python
# your generator here
```
"""


DEEPSEEK_VALIDATOR_USER_TEMPLATE = """\
Write a Python program that validates whether a test input is valid for the following competitive programming problem.
The program should read the test input from stdin and exit with code 0 if valid, code 1 if invalid.

{spec}

The validator should check:
1. Input format: correct number of lines, correct number of values per line, correct delimiters.
2. Constraint ranges: all values are within the bounds specified in the problem constraints.
3. Structural validity: any structural requirements (e.g., graph connectivity, tree structure, valid permutations, string character sets).

Be strict: reject any input that could cause undefined behavior in a correct solution.

Return exactly one complete Python program in a ```python block.

```python
# your validator here
```
"""


DEEPSEEK_CHECKER_USER_TEMPLATE = """\
Write a Python program that checks whether a contestant's output is correct for the following competitive programming problem.

The program reads three file paths as command-line arguments:
  sys.argv[1] = input file path
  sys.argv[2] = contestant's output file path
  sys.argv[3] = jury's expected output file path

Exit with code 0 if correct, code 1 if incorrect.

{spec}

Checker guidelines:
- Read the problem statement carefully to determine if the answer is unique or if multiple valid answers exist.
- If the answer is unique: compare contestant output to jury output, ignoring trailing whitespace and newlines.
- If multiple valid answers exist ("print any", "any valid answer", etc.): read the input and verify the contestant's answer satisfies all problem constraints independently.
- For YES/NO problems with construction: if both say NO, accept. If contestant says YES, verify the construction independently.
- For floating-point outputs: use the error tolerance specified in the problem statement. If none is specified, use 1e-6.
- Match the output format exactly as described in the problem (case, spacing, etc.).

Return exactly one complete Python program in a ```python block.

```python
import sys

def main():
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    answer_file = sys.argv[3]

    with open(input_file) as f:
        inp = f.read().split()
    with open(output_file) as f:
        out = f.read().split()
    with open(answer_file) as f:
        ans = f.read().split()

    if out == ans:
        sys.exit(0)
    else:
        sys.exit(1)

main()
```
"""


DEEPSEEK_SOLUTION_USER_TEMPLATE = """\
Solve this Python coding task.
Take your time and think carefully.

{spec}

Return exactly one complete Python program in a ```python block.
The program must read from standard input and write to standard output.

```python
# your solution here
```
"""


KIMI_SOLUTION_SYSTEM_PROMPT = """\
You are an expert Python competitive-programming assistant.
Output only runnable Python code in a single ```python code block.
The program must read from standard input and write to standard output.

```python
# your solution here
```
"""


KIMI_SOLUTION_USER_TEMPLATE = """\
Solve this Python coding task.

{spec}

Return exactly one complete Python program in a ```python block.
The program must read from standard input and write to standard output.
"""


GPTOSS_REASONING_LEVEL = "high"
GPTOSS_SOLUTION_SYSTEM_PROMPT = f"""\
Reasoning: {GPTOSS_REASONING_LEVEL}

You are an expert Python competitive-programming assistant.
Output only runnable Python code in a single ```python code block.
The program must read from standard input and write to standard output.

```python
# your solution here
```
"""

GPTOSS_SOLUTION_USER_TEMPLATE = """\
Solve this Python coding task.

{spec}

Return exactly one complete Python program in a ```python block.
The program must read from standard input and write to standard output.
"""


# ---------------------------------------------------------------------------
# Input-generation regimes
# ---------------------------------------------------------------------------
GENERATOR_RUNS: List[Tuple[int, str]] = [
    *[(100 + i, "boundary") for i in range(1, 11)],
    *[(200 + i, "random")   for i in range(1, 11)],
    *[(300 + i, "stress")   for i in range(1, 11)],
]


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
_PY_FENCE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PY_FENCE_OPEN_RE = re.compile(r"```(?:python|py)?\s*\n", re.IGNORECASE)
_INPUT_OUTSIDE_RE = re.compile(
    r"Input:\s*\n+```(?:[a-zA-Z0-9_+\-]*)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_GENERIC_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+\-]+)?\s*\n(.*?)```", re.DOTALL)


def _extract_python_block(text: str) -> str:
    """Pull the python code out of a `\\`\\`\\`python ... \\`\\`\\`` fenced
    block. Falls back gracefully on truncated responses."""
    m = _PY_FENCE_RE.search(text or "")
    if m:
        return m.group(1).strip()
    open_match = _PY_FENCE_OPEN_RE.search(text or "")
    if open_match:
        return (text[open_match.end():] or "").rstrip("`").strip()
    return ""


def _parse_explicit_inputs(completion: str) -> List[str]:
    """Parse fenced ``Input:`` blocks from a DeepSeek explicit-inputs response."""
    text = (completion or "").strip()
    if not text:
        return []
    inputs: List[str] = []
    for match in _INPUT_OUTSIDE_RE.finditer(text):
        stdin = match.group(1).strip()
        if stdin:
            inputs.append(stdin)
    if inputs:
        return inputs
    blocks = _GENERIC_FENCE_RE.findall(text) or [text]
    for block in blocks:
        m = re.search(r"Input:\s*\n(.*?)(?:\nOutput:|\Z)", block,
                      flags=re.DOTALL | re.IGNORECASE)
        if m:
            stdin = m.group(1).strip()
            if stdin:
                inputs.append(stdin)
        elif "Output:" not in block.lower() and "Input:" not in block:
            stripped = block.strip()
            if stripped and not stripped.startswith(("#", "def ")):
                inputs.append(stripped)
    return inputs


# ---------------------------------------------------------------------------
# Output equality (string match, whitespace-tolerant)
# ---------------------------------------------------------------------------
def _check_output_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    return a.strip() == b.strip()


# ---------------------------------------------------------------------------
# Generated-checker invocation: wrap the checker code so it runs against
# tempfile-backed input/output/answer paths.
# ---------------------------------------------------------------------------
def _run_generated_checker(checker_code: str, test_input: str,
                           contestant_output: str, jury_output: str,
                           time_limit: float) -> bool:
    if not checker_code:
        return False
    wrapper = f"""\
import sys, os, tempfile

checker_code = {checker_code!r}
test_input = {test_input!r}
contestant_output = {contestant_output!r}
jury_output = {jury_output!r}

tmpdir = tempfile.mkdtemp()
input_path = os.path.join(tmpdir, 'input.txt')
output_path = os.path.join(tmpdir, 'output.txt')
answer_path = os.path.join(tmpdir, 'answer.txt')

with open(input_path, 'w') as f: f.write(test_input)
with open(output_path, 'w') as f: f.write(contestant_output)
with open(answer_path, 'w') as f: f.write(jury_output)

sys.argv = ['checker', input_path, output_path, answer_path]
try:
    exec(checker_code)
    sys.exit(0)
except SystemExit as e:
    sys.exit(0 if e.code in (0, None) else 1)
except Exception:
    sys.exit(1)
"""
    try:
        result = eval_client.run_in_sandbox(wrapper, "", time_limit=time_limit)
    except Exception:
        return False
    return result.get("return_code") == 0


# ---------------------------------------------------------------------------
# Per-model generation helpers
# ---------------------------------------------------------------------------
def _ds_inputs(spec: str) -> Dict[str, Any]:
    resp = bedrock.call_deepseek(
        messages=[{"role": "user",
                   "content": DEEPSEEK_INPUT_GEN_USER_TEMPLATE.format(spec=spec)}])
    raw = bedrock.extract_converse_text(resp)
    return {"raw_completion": raw,
            "parsed_inputs": _parse_explicit_inputs(raw),
            "usage": bedrock.converse_usage(resp)}


def _ds_generator(spec: str) -> Dict[str, Any]:
    resp = bedrock.call_deepseek(
        messages=[{"role": "user",
                   "content": DEEPSEEK_GENERATOR_USER_TEMPLATE.format(spec=spec)}])
    raw = bedrock.extract_converse_text(resp)
    return {"raw_completion": raw,
            "generator_code": _extract_python_block(raw),
            "usage": bedrock.converse_usage(resp)}


def _ds_validator(spec: str) -> Dict[str, Any]:
    resp = bedrock.call_deepseek(
        messages=[{"role": "user",
                   "content": DEEPSEEK_VALIDATOR_USER_TEMPLATE.format(spec=spec)}])
    raw = bedrock.extract_converse_text(resp)
    return {"raw_completion": raw,
            "validator_code": _extract_python_block(raw),
            "usage": bedrock.converse_usage(resp)}


def _ds_checker(spec: str) -> Dict[str, Any]:
    resp = bedrock.call_deepseek(
        messages=[{"role": "user",
                   "content": DEEPSEEK_CHECKER_USER_TEMPLATE.format(spec=spec)}])
    raw = bedrock.extract_converse_text(resp)
    return {"raw_completion": raw,
            "checker_code": _extract_python_block(raw),
            "usage": bedrock.converse_usage(resp)}


def _ds_solution(spec: str) -> Dict[str, Any]:
    resp = bedrock.call_deepseek(
        messages=[{"role": "user",
                   "content": DEEPSEEK_SOLUTION_USER_TEMPLATE.format(spec=spec)}])
    raw = bedrock.extract_converse_text(resp)
    return {"raw_completion": raw,
            "solution_code": _extract_python_block(raw),
            "usage": bedrock.converse_usage(resp)}


def _kimi_solution(spec: str) -> Dict[str, Any]:
    resp = bedrock.call_kimi(
        system=KIMI_SOLUTION_SYSTEM_PROMPT,
        messages=[{"role": "user",
                   "content": KIMI_SOLUTION_USER_TEMPLATE.format(spec=spec)}])
    raw = bedrock.extract_converse_text(resp)
    return {"raw_completion": raw,
            "solution_code": _extract_python_block(raw),
            "usage": bedrock.converse_usage(resp)}


def _gptoss_solution(spec: str) -> Dict[str, Any]:
    resp = bedrock.call_gptoss(
        system=GPTOSS_SOLUTION_SYSTEM_PROMPT,
        messages=[{"role": "user",
                   "content": GPTOSS_SOLUTION_USER_TEMPLATE.format(spec=spec)}])
    raw = bedrock.extract_openai_text(resp)
    return {"raw_completion": raw,
            "solution_code": _extract_python_block(raw),
            "usage": bedrock.openai_usage(resp)}


_ARTIFACT_FNS = {
    "ds_inputs":       _ds_inputs,
    "ds_generator":    _ds_generator,
    "ds_validator":    _ds_validator,
    "ds_checker":      _ds_checker,
    "ds_solution":     _ds_solution,
    "kimi_solution":   _kimi_solution,
    "gptoss_solution": _gptoss_solution,
}


# ---------------------------------------------------------------------------
# Backend implementation
# ---------------------------------------------------------------------------
@dataclass
class MultiModelA10Backend:
    """Thesis-faithful A10 backend. Runs DeepSeek + Kimi + GPT-OSS in
    parallel, collects inputs via DeepSeek's generator, validates and runs
    each reference, and emits a consensus-agreed test bank.

    Requires a working Bedrock gateway with the three models routable —
    configure via the ``DECOMP_BEDROCK_URL`` environment variable.
    """
    eval_timeout: float = EVAL_TIMEOUT_SECONDS
    generator_runs: List[Tuple[int, str]] = field(default_factory=lambda: list(GENERATOR_RUNS))

    # For introspection.
    n_calls: int = field(default=0, init=False)

    def run(self, spec: str, out_dir: Path,
            time_limit: float = EVAL_TIMEOUT_SECONDS,
            retry_threshold: int = 5) -> Dict[str, Any]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.n_calls += 1

        first = self._run_once(spec, out_dir, time_limit)
        n_first = first.get("n_consensus_tests", 0) or 0
        if n_first > retry_threshold:
            return first

        log.info(f"A10 consensus thin ({n_first} tests <= {retry_threshold}); "
                 f"re-running into {out_dir}/rerun")
        rerun_dir = out_dir / "rerun"
        rerun_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._run_once(spec, rerun_dir, time_limit)
        except Exception as e:
            log.error(f"A10 rerun failed: {type(e).__name__}: {e}")
            return first

        return self._merge_and_write(out_dir, rerun_dir, first)

    # ------------------------------------------------------------------
    # One pass through the pipeline
    # ------------------------------------------------------------------
    def _run_once(self, spec: str, out_dir: Path,
                  time_limit: float) -> Dict[str, Any]:
        t0 = time.time()

        # Stage 1: 7-artifact parallel generation.
        artifacts: Dict[str, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=len(_ARTIFACT_FNS)) as pool:
            futures = {pool.submit(fn, spec): name for name, fn in _ARTIFACT_FNS.items()}
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    artifacts[name] = fut.result()
                except Exception as e:
                    log.error(f"A10 {name} failed: {type(e).__name__}: {e}")
                    artifacts[name] = {"error": f"{type(e).__name__}: {e}"}
                _write_json(out_dir / f"{name}.json", artifacts[name])

        ds_sol     = artifacts.get("ds_solution",     {}).get("solution_code", "")
        kimi_sol   = artifacts.get("kimi_solution",   {}).get("solution_code", "")
        gptoss_sol = artifacts.get("gptoss_solution", {}).get("solution_code", "")
        generator  = artifacts.get("ds_generator",    {}).get("generator_code", "")
        validator  = artifacts.get("ds_validator",    {}).get("validator_code", "")
        checker    = artifacts.get("ds_checker",      {}).get("checker_code", "")

        # Stage 2: collect inputs (explicit + 30 generator runs).
        collected = self._collect_inputs(
            artifacts.get("ds_inputs", {}).get("parsed_inputs", []),
            generator, time_limit,
        )
        _write_json(out_dir / "collected_inputs.json",
                    {"n": len(collected), "inputs": sorted(collected)[:200]})

        # Stage 3: validator filter.
        validated = self._validate(sorted(collected), validator, time_limit)
        _write_json(out_dir / "validated_inputs.json",
                    {"n": len(validated), "inputs": validated[:200]})

        # Stage 4: 3-way reference execution.
        solutions = [("deepseek", ds_sol), ("kimi", kimi_sol), ("gptoss", gptoss_sol)]
        input_runs = self._run_references(validated, solutions, time_limit)

        # Stage 5: drop broken solutions.
        model_names = [name for name, _ in solutions]
        success_count = {m: 0 for m in model_names}
        for _, outs in input_runs:
            for m in model_names:
                if outs[m].get("ok"):
                    success_count[m] += 1
        active = [m for m in model_names if success_count[m] > 0]
        excluded = [m for m in model_names if success_count[m] == 0]
        _write_json(out_dir / "execution_results.json", {
            "model_success_counts": success_count,
            "n_inputs": len(input_runs),
            "active_models": active, "excluded_models": excluded,
        })

        # Stage 6: consensus.
        consensus = self._consensus(input_runs, active, checker, time_limit)
        _write_json(out_dir / "consensus.json", {
            "n_tests": len(consensus),
            "test_cases": consensus,
            "active_models": active, "excluded_models": excluded,
        })

        _write_json(out_dir / "metadata.json", {
            "n_collected_inputs": len(collected),
            "n_validated_inputs": len(validated),
            "n_consensus_tests": len(consensus),
            "active_models": active, "excluded_models": excluded,
            "has_checker": bool(checker),
            "has_validator": bool(validator),
            "has_generator": bool(generator),
        })

        return {
            "ok": len(consensus) > 0,
            "n_consensus_tests": len(consensus),
            "active_models": active,
            "excluded_models": excluded,
            "rerun_used": False,
            "elapsed_s": round(time.time() - t0, 1),
        }

    # ------------------------------------------------------------------
    # Stage helpers
    # ------------------------------------------------------------------
    def _collect_inputs(self, explicit_inputs: List[str],
                        generator_code: str,
                        time_limit: float) -> set:
        collected: set = set()
        for raw in explicit_inputs:
            stripped = (raw or "").strip()
            if stripped:
                collected.add(stripped)

        if not generator_code:
            return collected

        for seed, strategy in self.generator_runs:
            wrapped = (f"import sys\nsys.argv = ['gen', '{seed}', "
                       f"'{strategy}']\n{generator_code}")
            try:
                result = eval_client.run_in_sandbox(wrapped, "", time_limit=time_limit)
            except Exception:
                continue
            if result.get("return_code") == 0:
                stdout = (result.get("stdout") or "").strip()
                if stdout:
                    collected.add(stdout)
        return collected

    def _validate(self, inputs: List[str], validator_code: str,
                  time_limit: float) -> List[str]:
        if not validator_code:
            return inputs
        kept: List[str] = []
        for inp in inputs:
            try:
                result = eval_client.run_in_sandbox(validator_code, inp + "\n",
                                                    time_limit=time_limit)
            except Exception:
                continue
            if result.get("return_code") == 0:
                kept.append(inp)
        return kept

    def _run_references(self, inputs: List[str],
                        solutions: List[Tuple[str, str]],
                        time_limit: float
                        ) -> List[Tuple[str, Dict[str, Dict[str, Any]]]]:
        def _one(inp: str) -> Tuple[str, Dict[str, Dict[str, Any]]]:
            outs: Dict[str, Dict[str, Any]] = {}
            for name, code in solutions:
                if not code:
                    outs[name] = {"ok": False, "stdout": "", "status": "NoSolution"}
                    continue
                try:
                    result = eval_client.run_in_sandbox(code, inp + "\n",
                                                        time_limit=time_limit)
                    outs[name] = {
                        "ok": result.get("return_code") == 0,
                        "stdout": result.get("stdout", "") or "",
                        "status": result.get("status", ""),
                    }
                except Exception as e:
                    outs[name] = {"ok": False, "stdout": "",
                                  "status": f"Error: {type(e).__name__}"}
            return inp, outs

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(_one, inputs))

    def _consensus(self, input_runs, active: List[str],
                   checker_code: str, time_limit: float) -> List[Dict[str, str]]:
        if len(active) < 2:
            return []
        consensus: List[Dict[str, str]] = []
        for inp, outs in input_runs:
            if not all(outs[m].get("ok") for m in active):
                continue
            outputs = {m: outs[m]["stdout"].strip() for m in active}
            agreed = self._agree(outputs, inp, checker_code, time_limit)
            if agreed is not None:
                consensus.append({"input": inp, "output": agreed})
        return consensus

    @staticmethod
    def _agree(outputs: Dict[str, str], inp: str, checker_code: str,
               time_limit: float) -> Optional[str]:
        values = list(outputs.values())
        if len(set(values)) == 1:
            return values[0]
        names = list(outputs.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = outputs[names[i]], outputs[names[j]]
                if not _check_output_equal(a, b) and not _run_generated_checker(
                        checker_code, inp, a, b, time_limit):
                    return None
        return values[0]

    # ------------------------------------------------------------------
    # Retry merge
    # ------------------------------------------------------------------
    @staticmethod
    def _merge_and_write(out_dir: Path, rerun_dir: Path,
                         first: Dict[str, Any]) -> Dict[str, Any]:
        cons_a = _read_consensus(out_dir / "consensus.json")
        cons_b = _read_consensus(rerun_dir / "consensus.json")
        merged_tests, n_conflicts = _merge_consensus(
            cons_a.get("test_cases", []), cons_b.get("test_cases", []))

        active = sorted(set(cons_a.get("active_models", []))
                        | set(cons_b.get("active_models", [])))
        excluded = sorted(set(cons_a.get("excluded_models", []))
                          & set(cons_b.get("excluded_models", [])))

        _write_json(out_dir / "consensus.json", {
            "n_tests": len(merged_tests),
            "test_cases": merged_tests,
            "active_models": active, "excluded_models": excluded,
            "rerun_used": True,
            "rerun_stats": {
                "run1_tests": cons_a.get("n_tests", 0),
                "run2_tests": cons_b.get("n_tests", 0),
                "conflicts_dropped": n_conflicts,
            },
        })
        return {
            "ok": len(merged_tests) > 0,
            "n_consensus_tests": len(merged_tests),
            "active_models": active,
            "excluded_models": excluded,
            "rerun_used": True,
            "elapsed_s": first.get("elapsed_s", 0.0),
        }


def _read_consensus(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {"n_tests": 0, "test_cases": [],
                "active_models": [], "excluded_models": []}


def _merge_consensus(tests_a: List[Dict], tests_b: List[Dict]
                     ) -> Tuple[List[Dict[str, str]], int]:
    merged: Dict[str, str] = {}
    conflicts: set = set()
    for t in tests_a:
        merged[t["input"]] = t["output"]
    for t in tests_b:
        inp = t["input"]
        out = t["output"]
        if inp in merged:
            if merged[inp] != out:
                conflicts.add(inp)
        else:
            merged[inp] = out
    for inp in conflicts:
        merged.pop(inp, None)
    return [{"input": i, "output": o} for i, o in merged.items()], len(conflicts)


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))

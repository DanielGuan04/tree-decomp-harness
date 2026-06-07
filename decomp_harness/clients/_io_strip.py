"""
I/O boilerplate stripping for sub-solutions injected into the compose context.

When a sub-solution is shown to the solver as part of the compose gate's
prior turns, showing it as a complete standalone program — with ``import
sys``, ``input()``, ``print(...)`` calls, an ``if __name__ == '__main__':``
block — tends to push the solver into "produce another standalone program"
mode rather than "reuse these primitives". Stripping the I/O wrapping
removes the standalone framing.

``prepare_for_compose`` is the only entry point intended for external use.
"""
from __future__ import annotations

import ast
import io
import tokenize


def strip_python_comments(code: str) -> str:
    """Strip ``#`` comments while preserving every string literal (including
    docstrings and f-strings)."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenizeError, IndentationError):
        return code
    kept = [tok for tok in tokens if tok.type != tokenize.COMMENT]
    try:
        out = tokenize.untokenize(kept)
    except Exception:
        return code
    return _collapse_blank_runs(out)


def strip_io_boilerplate(code: str) -> str:
    """Remove imports, the ``def solve():`` wrapper, ``if __name__ == '__main__':``,
    ``sys.setrecursionlimit``, and obvious bare ``print``/``sys.stdout.write``
    calls. Keeps all top-level helper functions and algorithmic logic intact.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    body = list(tree.body)
    solve_func = next(
        (n for n in body if isinstance(n, ast.FunctionDef) and n.name == "solve"),
        None,
    )

    if solve_func is not None:
        kept: list = []
        for node in body:
            if node is solve_func or _is_obvious_io(node):
                continue
            kept.append(node)
        for node in solve_func.body:
            if not _is_obvious_io(node):
                kept.append(node)
    else:
        kept = [n for n in body if not _is_obvious_io(n)]

    if not kept:
        return code

    try:
        out = "\n\n".join(ast.unparse(n) for n in kept)
    except Exception:
        return code
    return _collapse_blank_runs(out)


def prepare_for_compose(code: str,
                    strip_comments: bool = True,
                    strip_io: bool = True) -> str:
    """Apply both passes for compose-context injection."""
    out = code
    if strip_comments:
        out = strip_python_comments(out)
    if strip_io:
        out = strip_io_boilerplate(out)
    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _is_obvious_io(node: ast.AST) -> bool:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
        try:
            if isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__":
                return True
        except Exception:
            pass
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        unp = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
        if "sys.setrecursionlimit" in unp:
            return True
        if "sys.stdout.write" in unp:
            return True
        if unp.startswith("print(") and any(
            kw in unp.lower() for kw in ("total", "output", "ans")
        ):
            return True
        # Entry-point launcher calls like ``solve()``, ``main()``, ``run()``.
        if unp.endswith("()") and not any(c in unp for c in "+-*/"):
            callee = unp.rstrip("()")
            if callee in ("solve", "main", "run"):
                return True
    return False


def _collapse_blank_runs(text: str) -> str:
    lines = [ln.rstrip() for ln in text.splitlines()]
    out: list = []
    prev_blank = False
    for ln in lines:
        is_blank = ln == ""
        if is_blank and prev_blank:
            continue
        out.append(ln)
        prev_blank = is_blank
    return "\n".join(out).rstrip() + "\n"

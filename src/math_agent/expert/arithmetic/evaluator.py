"""Safe, step-by-step arithmetic expression evaluator.

Evaluates a numeric expression one operation at a time, honoring order of
operations (PEMDAS), using Python's ``ast`` module. It never calls ``eval``
and rejects anything that is not a pure numeric arithmetic expression, which
prevents arbitrary code execution.
"""

from __future__ import annotations

import ast
from typing import Any

from ..base import Step

_BINOPS: dict[type[ast.operator], tuple[str, Any]] = {
    ast.Add: ("+", lambda a, b: a + b),
    ast.Sub: ("-", lambda a, b: a - b),
    ast.Mult: ("*", lambda a, b: a * b),
    ast.Div: ("/", lambda a, b: a / b),
    ast.FloorDiv: ("//", lambda a, b: a // b),
    ast.Mod: ("%", lambda a, b: a % b),
    ast.Pow: ("**", lambda a, b: a ** b),
}
_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def fmt(value: Any) -> str:
    """Format a number cleanly (drop trailing .0 on whole floats)."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def evaluate_steps(expr: str) -> tuple[Any, list[Step]]:
    """Evaluate ``expr`` and return ``(answer, steps)``."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Could not parse expression: {expr!r}") from exc

    node = tree.body
    _validate(node)

    steps: list[Step] = [Step("Expression", ast.unparse(node))]
    guard = 0
    while not isinstance(node, ast.Constant):
        node, change = _reduce_once(node)
        if change is not None:
            steps.append(Step("Evaluate", change))
        guard += 1
        if guard > 200:  # safety against pathological input
            raise ValueError("Expression too complex to evaluate.")

    answer = node.value
    if isinstance(answer, float) and answer.is_integer():
        answer = int(answer)
    return answer, steps


def _validate(node: ast.AST) -> None:
    """Reject anything that is not a pure numeric arithmetic expression."""
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed.")
    elif isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise ValueError("Unsupported operator.")
        _validate(node.left)
        _validate(node.right)
    elif isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARYOPS:
            raise ValueError("Unsupported unary operator.")
        _validate(node.operand)
    else:
        raise ValueError("Expression contains a disallowed element.")


def _reduce_once(node: ast.AST) -> tuple[ast.AST, str | None]:
    """Reduce the leftmost-innermost evaluable operation by one step."""
    if isinstance(node, ast.Constant):
        return node, None

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.operand, ast.Constant):
            fn = _UNARYOPS[type(node.op)]
            value = fn(node.operand.value)
            sym = "-" if isinstance(node.op, ast.USub) else "+"
            return ast.Constant(value), f"{sym}{fmt(node.operand.value)} = {fmt(value)}"
        node.operand, change = _reduce_once(node.operand)
        return node, change

    if isinstance(node, ast.BinOp):
        left_const = isinstance(node.left, ast.Constant)
        right_const = isinstance(node.right, ast.Constant)
        if left_const and right_const:
            sym, fn = _BINOPS[type(node.op)]
            a, b = node.left.value, node.right.value
            if isinstance(node.op, (ast.Div, ast.Mod, ast.FloorDiv)) and b == 0:
                raise ZeroDivisionError("Division or modulo by zero is undefined.")
            value = fn(a, b)
            return ast.Constant(value), f"{fmt(a)} {sym} {fmt(b)} = {fmt(value)}"
        if not left_const:
            node.left, change = _reduce_once(node.left)
        else:
            node.right, change = _reduce_once(node.right)
        return node, change

    raise ValueError("Unsupported expression node.")

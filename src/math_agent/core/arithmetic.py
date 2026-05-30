"""Arithmetic: exact and floating-point operations, order of operations, fractions."""

from __future__ import annotations

from fractions import Fraction
from typing import Union

import sympy as sp

Number = Union[int, float, Fraction]


class Arithmetic:
    """Basic numeric operations plus safe expression evaluation."""

    def add(self, a: Number, b: Number) -> Number:
        return a + b

    def subtract(self, a: Number, b: Number) -> Number:
        return a - b

    def multiply(self, a: Number, b: Number) -> Number:
        return a * b

    def divide(self, a: Number, b: Number) -> Number:
        if b == 0:
            raise ZeroDivisionError("Division by zero is undefined.")
        return a / b

    def mod(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("Modulo by zero is undefined.")
        return a % b

    def power(self, a: Number, b: Number) -> Number:
        return a ** b

    def reduce_fraction(self, numerator: int, denominator: int) -> Fraction:
        """Reduce a fraction to lowest terms."""
        return Fraction(numerator, denominator)

    def evaluate(self, expression: str) -> Number:
        """Safely evaluate an arithmetic expression honoring order of operations.

        Uses SymPy parsing instead of `eval` to avoid arbitrary code execution.
        """
        result = sp.sympify(expression, evaluate=True)
        if not result.free_symbols:
            value = result.evalf()
            # Return an int when the result is a whole number.
            if value == int(value):
                return int(value)
            return float(value)
        raise ValueError("Expression contains free variables; use the algebra module.")

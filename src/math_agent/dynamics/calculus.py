"""Calculus: limits, derivatives, integrals, gradients, Taylor series."""

from __future__ import annotations

from typing import List, Optional

import sympy as sp


class Calculus:
    """Symbolic calculus via SymPy."""

    def derivative(self, expression: str, symbol: str = "x", order: int = 1) -> str:
        var = sp.Symbol(symbol)
        return str(sp.diff(sp.sympify(expression), var, order))

    def integral(
        self,
        expression: str,
        symbol: str = "x",
        lower: Optional[float] = None,
        upper: Optional[float] = None,
    ) -> str:
        """Indefinite integral, or definite when bounds are supplied."""
        var = sp.Symbol(symbol)
        expr = sp.sympify(expression)
        if lower is None or upper is None:
            return str(sp.integrate(expr, var))
        return str(sp.integrate(expr, (var, lower, upper)))

    def limit(self, expression: str, symbol: str, point: str, direction: str = "+") -> str:
        var = sp.Symbol(symbol)
        target = sp.sympify(point)
        return str(sp.limit(sp.sympify(expression), var, target, dir=direction))

    def gradient(self, expression: str, symbols: List[str]) -> List[str]:
        expr = sp.sympify(expression)
        return [str(sp.diff(expr, sp.Symbol(s))) for s in symbols]

    def taylor(self, expression: str, symbol: str, around: float, order: int) -> str:
        var = sp.Symbol(symbol)
        series = sp.series(sp.sympify(expression), var, around, order).removeO()
        return str(series)

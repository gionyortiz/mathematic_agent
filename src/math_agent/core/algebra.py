"""Algebra: symbolic manipulation powered by SymPy."""

from __future__ import annotations

from typing import Dict, List

import sympy as sp


class Algebra:
    """Symbolic equation solving, factoring, simplification and expansion."""

    def _to_expr(self, expression: str) -> sp.Expr:
        return sp.sympify(expression)

    def simplify(self, expression: str) -> str:
        return str(sp.simplify(self._to_expr(expression)))

    def expand(self, expression: str) -> str:
        return str(sp.expand(self._to_expr(expression)))

    def factor(self, expression: str) -> str:
        return str(sp.factor(self._to_expr(expression)))

    def solve_equation(self, equation: str, symbol: str = "x") -> List[str]:
        """Solve a single equation. Accepts 'lhs = rhs' or an expression set to 0."""
        var = sp.Symbol(symbol)
        if "=" in equation:
            lhs, rhs = equation.split("=", 1)
            expr = sp.Eq(sp.sympify(lhs), sp.sympify(rhs))
        else:
            expr = sp.sympify(equation)
        solutions = sp.solve(expr, var, dict=False)
        return [str(s) for s in solutions]

    def solve_system(self, equations: List[str], symbols: List[str]) -> Dict[str, str]:
        """Solve a system of equations for the given symbols."""
        syms = sp.symbols(symbols)
        if not isinstance(syms, (list, tuple)):
            syms = (syms,)
        eqs = []
        for eq in equations:
            if "=" in eq:
                lhs, rhs = eq.split("=", 1)
                eqs.append(sp.Eq(sp.sympify(lhs), sp.sympify(rhs)))
            else:
                eqs.append(sp.sympify(eq))
        solution = sp.solve(eqs, syms, dict=True)
        if not solution:
            return {}
        return {str(k): str(v) for k, v in solution[0].items()}

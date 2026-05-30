"""Differential equations: symbolic ODE solving."""

from __future__ import annotations

from typing import Dict, Optional

import sympy as sp


class DifferentialEquations:
    """Solve ordinary differential equations symbolically."""

    def solve_ode(
        self,
        equation: str,
        func: str = "y",
        symbol: str = "x",
        ics: Optional[Dict[str, float]] = None,
    ) -> str:
        """Solve an ODE.

        `equation` uses the function name and its derivatives, e.g.
        "y'' - 3*y' + 2*y" (set equal to 0) or "y'' - 3*y' + 2*y = 0".
        Derivatives are written with apostrophes.
        """
        x = sp.Symbol(symbol)
        y = sp.Function(func)

        def parse(side: str) -> sp.Expr:
            # Replace y'' , y' , y with SymPy derivative/function forms.
            side = side.replace(f"{func}''", f"Derivative({func}(x), x, x)")
            side = side.replace(f"{func}'", f"Derivative({func}(x), x)")
            # Bare function name -> y(x), but not inside already-formed y(x).
            side = side.replace(f"{func}(x)", "__YX__")
            side = side.replace(func, f"{func}(x)")
            side = side.replace("__YX__", f"{func}(x)")
            return sp.sympify(side, locals={func: y, symbol: x})

        if "=" in equation:
            lhs, rhs = equation.split("=", 1)
            ode = sp.Eq(parse(lhs), parse(rhs))
        else:
            ode = sp.Eq(parse(equation), 0)

        if ics:
            parsed_ics = {sp.sympify(k, locals={func: y, symbol: x}): v for k, v in ics.items()}
            solution = sp.dsolve(ode, y(x), ics=parsed_ics)
        else:
            solution = sp.dsolve(ode, y(x))
        return str(solution)

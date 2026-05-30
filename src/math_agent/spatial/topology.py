"""Topology: basic invariants and continuity checks."""

from __future__ import annotations

from typing import List

import sympy as sp


class Topology:
    """Introductory topological reasoning."""

    def euler_characteristic(self, vertices: int, edges: int, faces: int) -> int:
        """V - E + F. For convex polyhedra this equals 2."""
        return vertices - edges + faces

    def genus_from_euler(self, euler_characteristic: int) -> int:
        """For a closed orientable surface: chi = 2 - 2g  =>  g = (2 - chi) / 2."""
        return (2 - euler_characteristic) // 2

    def is_continuous(self, expression: str, symbol: str, point: float) -> bool:
        """Check continuity of a single-variable function at a point.

        Continuous when the two-sided limit exists and equals the function value.
        """
        var = sp.Symbol(symbol)
        expr = sp.sympify(expression)
        value = expr.subs(var, point)
        left = sp.limit(expr, var, point, dir="-")
        right = sp.limit(expr, var, point, dir="+")
        return bool(left == right == value and value.is_finite)

    def betti_numbers_sphere(self, dimension: int) -> List[int]:
        """Betti numbers of an n-sphere: b0 = bn = 1, all others 0."""
        betti = [0] * (dimension + 1)
        betti[0] = 1
        betti[dimension] = 1
        if dimension == 0:
            return [2]
        return betti

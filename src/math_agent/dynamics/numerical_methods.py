"""Numerical methods: Euler, Runge-Kutta 4, and Verlet integration.

Euler's Method is the technique Katherine Johnson used to approximate John Glenn's
reentry trajectory. Here it is implemented as a first-class, general-purpose solver.
"""

from __future__ import annotations

from typing import Callable, List, Tuple, Union

import sympy as sp

# An ODE right-hand side dy/dt = f(t, y), as a callable or a string in t and y.
RHS = Union[Callable[[float, float], float], str]


def _as_callable(f: RHS) -> Callable[[float, float], float]:
    if callable(f):
        return f
    t, y = sp.symbols("t y")
    expr = sp.sympify(f)
    lam = sp.lambdify((t, y), expr, "math")
    return lambda tv, yv: float(lam(tv, yv))


class NumericalMethods:
    """Step-based numerical integrators for first-order ODEs dy/dt = f(t, y)."""

    def euler(
        self, f: RHS, y0: float, t0: float, h: float, steps: int
    ) -> List[Tuple[float, float]]:
        """Forward Euler's Method. Returns a list of (t, y) samples."""
        func = _as_callable(f)
        t, y = t0, y0
        trajectory = [(t, y)]
        for _ in range(steps):
            y = y + h * func(t, y)
            t = t + h
            trajectory.append((t, y))
        return trajectory

    def runge_kutta4(
        self, f: RHS, y0: float, t0: float, h: float, steps: int
    ) -> List[Tuple[float, float]]:
        """Classic 4th-order Runge-Kutta. Far more accurate than Euler."""
        func = _as_callable(f)
        t, y = t0, y0
        trajectory = [(t, y)]
        for _ in range(steps):
            k1 = func(t, y)
            k2 = func(t + h / 2, y + h / 2 * k1)
            k3 = func(t + h / 2, y + h / 2 * k2)
            k4 = func(t + h, y + h * k3)
            y = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            t = t + h
            trajectory.append((t, y))
        return trajectory

    def verlet(
        self,
        acceleration: Callable[[float], float],
        x0: float,
        v0: float,
        h: float,
        steps: int,
    ) -> List[Tuple[float, float, float]]:
        """Velocity Verlet integration for a(x). Returns (t, x, v) samples.

        Well suited to orbital/gravitational simulation because it conserves energy.
        """
        t, x, v = 0.0, x0, v0
        a = acceleration(x)
        trajectory = [(t, x, v)]
        for _ in range(steps):
            x_new = x + v * h + 0.5 * a * h * h
            a_new = acceleration(x_new)
            v_new = v + 0.5 * (a + a_new) * h
            t += h
            x, v, a = x_new, v_new, a_new
            trajectory.append((t, x, v))
        return trajectory

"""Problem router: a lightweight natural-language dispatcher.

Inspects a free-text query, picks the most relevant module, and returns a
suggested module + operation. This is a heuristic keyword router — the structured
API (MathAgent's typed methods) remains the precise way to call each module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Route:
    module: str
    operation: str
    confidence: float


# (regex, module, operation) ordered by specificity.
_RULES: List[Tuple[str, str, str]] = [
    (r"\b(nxq warp|giony warp|aurora warp|magnetic warp|coil warp|superconducting warp)\b", "nxq_magnetic_warp_drive", "analyze"),
    (r"\b(alcubierre|negative energy|exotic matter|casimir|warp theory)\b", "academic_warp_theory", "analyze"),
    (r"\b(warp drive|warp metric|warp bubble)\b", "nxq_magnetic_warp_drive", "analyze"),
    (r"\b(monte\s*carlo|montecarlo|stochastic simulation|random sampling)\b", "monte_carlo", "estimate_pi"),
    (r"\b(reentry|re-entry)\b", "orbital_mechanics", "reentry_angle"),
    (r"\b(hohmann|transfer orbit)\b", "orbital_mechanics", "hohmann_transfer"),
    (r"\b(orbit|orbital|escape velocity|kepler|launch window|rendezvous)\b", "orbital_mechanics", "orbital_velocity"),
    (r"\b(encrypt|decrypt|rsa|public key|private key)\b", "rsa", "generate_keys"),
    (r"\b(prime|gcd|lcm|modular|mod inverse|factoriz)\b", "number_theory", "is_prime"),
    (r"\b(euler'?s? method|runge|kutta|verlet|numerical)\b", "numerical_methods", "euler"),
    (r"\b(differential equation|ode|dy/dx|y''|y')\b", "differential_equations", "solve_ode"),
    (r"\b(derivative|integral|integrate|limit|gradient|taylor)\b", "calculus", "derivative"),
    (r"\b(permutation|combination|factorial|partition|how many ways)\b", "combinatorics", "combinations_count"),
    (r"\b(probab|bayes|distribution|expected value|likelihood)\b", "probability", "bayes"),
    (r"\b(regression|mean|median|std|hypothesis|t-test|curve fit)\b", "statistics", "describe"),
    (r"\b(matrix|determinant|eigen|vector|linear system)\b", "linear_algebra", "determinant"),
    (r"\b(conic|ellipse|parabola|hyperbola|trajectory|coordinate)\b", "analytic_geometry", "conic_classify"),
    (r"\b(euler characteristic|topolog|continuous|genus|betti)\b", "topology", "euler_characteristic"),
    (r"\b(distance|angle|area|polygon|circle|sphere|triangle)\b", "geometry", "distance"),
    (r"\b(solve|factor|simplify|expand|equation)\b", "algebra", "solve_equation"),
    (r"[0-9].*[+\-*/^].*[0-9]", "arithmetic", "evaluate"),
]


class Router:
    """Heuristic query classifier."""

    def route(self, query: str) -> Route:
        text = query.lower()
        for pattern, module, operation in _RULES:
            if re.search(pattern, text):
                return Route(module=module, operation=operation, confidence=0.8)
        return Route(module="arithmetic", operation="evaluate", confidence=0.2)

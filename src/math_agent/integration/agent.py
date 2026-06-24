"""MathAgent: the unified facade over every mathematical module.

Use it as a library:

    from math_agent import MathAgent
    agent = MathAgent()
    agent.calculus.derivative("sin(x)")          # -> 'cos(x)'
    agent.orbital.orbital_velocity(6.771e6)       # LEO speed in m/s
    agent.solve("integral of x^2")                # natural-language routing
"""

from __future__ import annotations

from typing import Any, Dict

from ..applied.nbody import load_preset
from ..applied.monte_carlo import MonteCarlo
from ..applied.orbital_mechanics import OrbitalMechanics
from ..applied.orbit_propagator import OrbitPropagator
from ..applied.rsa import RSA
from ..expert.academic_warp_theory import AcademicWarpTheoryExpert
from ..expert.advanced_physics import AdvancedPhysicsExpert
from ..core.algebra import Algebra
from ..core.arithmetic import Arithmetic
from ..core.combinatorics import Combinatorics
from ..core.linear_algebra import LinearAlgebra
from ..core.number_theory import NumberTheory
from ..data.probability import Probability
from ..data.statistics_module import Statistics
from ..dynamics.calculus import Calculus
from ..dynamics.differential_equations import DifferentialEquations
from ..dynamics.numerical_methods import NumericalMethods
from ..spatial.analytic_geometry import AnalyticGeometry
from ..spatial.geometry import Geometry
from ..spatial.topology import Topology
from .personality import frame, get_mode
from .router import Router
from .intent import IntentClassifier


class MathAgent:
    """Top-level integration brain exposing all modules."""

    def __init__(self, mode: str = "engineer") -> None:
        # Core
        self.arithmetic = Arithmetic()
        self.algebra = Algebra()
        self.linear_algebra = LinearAlgebra()
        self.number_theory = NumberTheory()
        self.combinatorics = Combinatorics()
        # Spatial
        self.geometry = Geometry()
        self.analytic_geometry = AnalyticGeometry()
        self.topology = Topology()
        # Dynamics
        self.calculus = Calculus()
        self.differential_equations = DifferentialEquations()
        self.numerical = NumericalMethods()
        # Data
        self.probability = Probability()
        self.statistics = Statistics()
        # Applied
        self.rsa = RSA()
        self.monte_carlo = MonteCarlo()
        self.orbital = OrbitalMechanics()
        self.propagator = OrbitPropagator()
        self.load_system = load_preset  # build an NBodySimulator from a preset name
        self.advanced_physics = AdvancedPhysicsExpert()  # NXQ magnetic warp drive expert
        self.nxq_magnetic_warp_drive = self.advanced_physics
        self.academic_warp_theory = AcademicWarpTheoryExpert()
        # Integration
        self.router = Router()
        self.intent = IntentClassifier()
        self.mode = mode

        self._modules: Dict[str, Any] = {
            "arithmetic": self.arithmetic,
            "algebra": self.algebra,
            "linear_algebra": self.linear_algebra,
            "number_theory": self.number_theory,
            "combinatorics": self.combinatorics,
            "geometry": self.geometry,
            "analytic_geometry": self.analytic_geometry,
            "topology": self.topology,
            "calculus": self.calculus,
            "differential_equations": self.differential_equations,
            "numerical_methods": self.numerical,
            "probability": self.probability,
            "statistics": self.statistics,
            "rsa": self.rsa,
            "monte_carlo": self.monte_carlo,
            "orbital_mechanics": self.orbital,
            "advanced_physics": self.advanced_physics,
            "nxq_magnetic_warp_drive": self.nxq_magnetic_warp_drive,
            "academic_warp_theory": self.academic_warp_theory,
        }

    def set_mode(self, mode: str) -> None:
        self.mode = get_mode(mode).name

    def classify(self, query: str) -> Dict[str, Any]:
        """Return the routing decision for a natural-language query."""
        route = self.router.route(query)
        return {
            "module": route.module,
            "suggested_operation": route.operation,
            "confidence": route.confidence,
        }

    def plan(self, query: str) -> Dict[str, Any]:
        """Decompose a (possibly compound) query into an ordered intent plan."""
        return self.intent.classify(query).as_dict()

    def solve(self, query: str) -> str:
        """Best-effort natural-language solver.

        Routes the query, and for the common case of a plain arithmetic or
        symbolic expression, computes a concrete answer. For specialized
        domains it returns guidance pointing at the precise typed method.
        """
        route = self.router.route(query)
        module = route.module

        try:
            if module == "arithmetic":
                expr = self._extract_expression(query)
                result = self.arithmetic.evaluate(expr)
                return frame(self.mode, f"{expr} = {result}")
            if module == "algebra":
                expr = self._extract_expression(query)
                if "=" in expr or "x" in expr:
                    sols = self.algebra.solve_equation(expr)
                    return frame(self.mode, f"Solutions: {sols}")
                return frame(self.mode, f"Simplified: {self.algebra.simplify(expr)}")
            if module == "calculus":
                expr = self._extract_expression(query)
                if "integral" in query.lower() or "integrate" in query.lower():
                    return frame(self.mode, f"Integral: {self.calculus.integral(expr)}")
                return frame(self.mode, f"Derivative: {self.calculus.derivative(expr)}")
            if module == "monte_carlo":
                q = query.lower()
                sample_match = __import__("re").search(r"(\d+)", q)
                samples = int(sample_match.group(1)) if sample_match else 100_000
                if "pi" in q:
                    result = self.monte_carlo.estimate_pi(samples=samples)
                    return frame(self.mode, f"Monte Carlo pi estimate: {result['pi_estimate']}")
                return frame(
                    self.mode,
                    "Monte Carlo ready. Use agent.monte_carlo.integrate(expression, a, b, samples, seed) "
                    "or agent.monte_carlo.random_walk_1d(steps, trials, seed).",
                )
            if module in {"advanced_physics", "nxq_magnetic_warp_drive"}:
                result = self.nxq_magnetic_warp_drive.run(query)
                return frame(self.mode, str(result.answer))
            if module == "academic_warp_theory":
                result = self.academic_warp_theory.run(query)
                return frame(self.mode, str(result.answer))
        except Exception as exc:  # noqa: BLE001 - surface a friendly message
            return frame(self.mode, f"Could not auto-solve '{query}': {exc}. "
                                    f"Try agent.{module} directly.")

        return frame(
            self.mode,
            f"This looks like a {module.replace('_', ' ')} problem. "
            f"Call agent.{module}.{route.operation}(...) with structured inputs.",
        )

    @staticmethod
    def _extract_expression(query: str) -> str:
        """Pull a math expression out of a sentence (drop leading words)."""
        for keyword in ("of", "for", ":", "="):
            idx = query.lower().find(keyword)
            if keyword in ("of", "for") and idx != -1:
                return query[idx + len(keyword):].strip()
        # Strip common verbs.
        cleaned = query
        for verb in ("derivative", "integral", "integrate", "simplify",
                     "solve", "compute", "calculate", "evaluate", "the", "of"):
            cleaned = cleaned.replace(verb, "").replace(verb.capitalize(), "")
        return cleaned.strip(" ?.")

"""Dynamical Systems Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DynamicalSystemsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DynamicalSystemsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DynamicalSystemsExpert(ExpertModule):
    name = "dynamical_systems"
    description = (
        "Dynamical systems expert for continuous and discrete systems, phase space, "
        "fixed points, equilibria, stability, trace-determinant classification, "
        "eigenvalue stability, logistic maps, Lyapunov exponents, cobweb iterations, "
        "orbits, bifurcation thresholds, contractions, invariant intervals, and phase lines."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define dynamical systems",
            "classify system type continuous",
            "orbit map expression r*x*(1-x) x0 0.2 steps 5 r 3.2",
            "fixed points map expression x^2",
            "fixed point stability map expression r*x*(1-x) point 0 r 2.5",
            "equilibrium ode expression y*(1-y)",
            "trace determinant trace -3 determinant 2",
            "eigen stability eigenvalues -1 -2",
            "logistic map r 3.2 x0 0.2 steps 10",
            "logistic fixed points r 3.2",
            "logistic stability r 2.5",
            "lyapunov logistic r 4 x0 0.2 steps 100",
            "cobweb map expression r*x*(1-x) x0 0.2 steps 5 r 3.2",
            "bifurcation logistic r 3.2",
            "contraction check lipschitz 0.8",
            "invariant interval map expression r*x*(1-x) lower 0 upper 1 samples 20 r 3.2",
            "phase line expression y*(1-y) points -1 0.5 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "dynamical systems", "dynamical system", "phase space",
            "fixed point", "equilibrium", "orbit map", "stability map",
            "equilibrium stability", "trace determinant", "eigen stability",
            "logistic map", "logistic fixed", "logistic stability",
            "lyapunov", "cobweb", "bifurcation", "contraction check",
            "invariant interval", "phase line",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Order: most-specific first.
        if "classify system type" in q:
            return self._mk("classify_system_type", raw, {
                "system_type": self._word_after(q, "type", default="unknown"),
            })
        if "orbit map" in q:
            return self._mk("orbit_map", raw, {
                "expression": self._between(raw, "expression", "x0"),
                "x0": self._num(q, ("x0",)),
                "steps": int(self._nonneg(q, ("steps", "n"))),
                "parameters": self._params(q),
            })
        if "fixed point stability map" in q:
            return self._mk("fixed_point_stability_map", raw, {
                "expression": self._between(raw, "expression", "point"),
                "point": self._num(q, ("point", "x")),
                "parameters": self._params(q),
            })
        if "fixed points map" in q:
            return self._mk("fixed_points_map", raw, {
                "expression": self._after(raw, "expression"),
                "parameters": self._params(q),
            })
        if "equilibrium stability ode" in q:
            return self._mk("equilibrium_stability_ode", raw, {
                "expression": self._between(raw, "expression", "point"),
                "point": self._num(q, ("point", "y")),
                "parameters": self._params(q),
            })
        if "equilibrium ode" in q:
            return self._mk("equilibria_ode", raw, {
                "expression": self._after(raw, "expression"),
                "parameters": self._params(q),
            })
        if "trace determinant" in q:
            return self._mk("trace_determinant_stability", raw, {
                "trace": self._num(q, ("trace",)),
                "determinant": self._num(q, ("determinant", "det")),
            })
        if "eigen stability" in q:
            return self._mk("eigenvalue_stability", raw, {
                "eigenvalues": self._vec_after(q, "eigenvalues"),
            })
        if "logistic fixed points" in q:
            return self._mk("logistic_fixed_points", raw, {"r": self._num(q, ("r",))})
        if "logistic stability" in q:
            return self._mk("logistic_stability", raw, {"r": self._num(q, ("r",))})
        if "lyapunov logistic" in q:
            return self._mk("lyapunov_logistic", raw, {
                "r": self._num(q, ("r",)),
                "x0": self._num(q, ("x0",)),
                "steps": int(self._pos(q, ("steps", "n"))),
            })
        if "logistic map" in q:
            return self._mk("logistic_map", raw, {
                "r": self._num(q, ("r",)),
                "x0": self._num(q, ("x0",)),
                "steps": int(self._nonneg(q, ("steps", "n"))),
            })
        if "cobweb" in q:
            return self._mk("cobweb_iteration", raw, {
                "expression": self._between(raw, "expression", "x0"),
                "x0": self._num(q, ("x0",)),
                "steps": int(self._nonneg(q, ("steps", "n"))),
                "parameters": self._params(q),
            })
        if "bifurcation logistic" in q:
            return self._mk("logistic_bifurcation_regime", raw, {"r": self._num(q, ("r",))})
        if "contraction check" in q:
            return self._mk("contraction_check", raw, {"lipschitz": self._nonneg(q, ("lipschitz", "l"))})
        if "invariant interval" in q:
            return self._mk("invariant_interval_sample_check", raw, {
                "expression": self._between(raw, "expression", "lower"),
                "lower": self._num(q, ("lower",)),
                "upper": self._num(q, ("upper",)),
                "samples": int(self._pos(q, ("samples",), default=25)),
                "parameters": self._params(q),
            })
        if "phase line" in q:
            return self._mk("phase_line_signs", raw, {
                "expression": self._between(raw, "expression", "points"),
                "points": self._vec_after(q, "points"),
                "parameters": self._params(q),
            })
        if any(t in q for t in ("define", "what is", "explain")) or "dynamical system" in q:
            return self._mk("definition", raw, {"topic": self._topic(q)})

        raise ValueError("Could not parse dynamical systems query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "classify_system_type": self._solve_classify_system_type,
            "orbit_map": self._solve_orbit_map,
            "fixed_points_map": self._solve_fixed_points_map,
            "fixed_point_stability_map": self._solve_fixed_point_stability_map,
            "equilibria_ode": self._solve_equilibria_ode,
            "equilibrium_stability_ode": self._solve_equilibrium_stability_ode,
            "trace_determinant_stability": self._solve_trace_determinant_stability,
            "eigenvalue_stability": self._solve_eigenvalue_stability,
            "logistic_map": self._solve_logistic_map,
            "logistic_fixed_points": self._solve_logistic_fixed_points,
            "logistic_stability": self._solve_logistic_stability,
            "lyapunov_logistic": self._solve_lyapunov_logistic,
            "cobweb_iteration": self._solve_cobweb_iteration,
            "logistic_bifurcation_regime": self._solve_logistic_bifurcation_regime,
            "contraction_check": self._solve_contraction_check,
            "invariant_interval_sample_check": self._solve_invariant_interval,
            "phase_line_signs": self._solve_phase_line_signs,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown dynamical systems kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DynamicalSystemsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            actual = answer.result[expected["key"]]
            value = expected["value"]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DynamicalSystemsAnswer):
            return f"Dynamical systems result: {answer}"
        lines = [
            "Dynamical Systems Expert Decision",
            "---------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")
        lines.extend([
            "",
            "Assumptions:",
            *[f"  - {item}" for item in answer.assumptions],
            "",
            "Verification checks:",
            *[f"  - {item}" for item in answer.checks],
            "",
            f"Confidence: {answer.confidence:.2f}",
            "",
            f"Answer: {answer.result}",
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    # ----- solvers ----------------------------------------------------

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("dynamical_systems"))
        return self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96), [Step("Retrieve definition", topic)]

    def _solve_classify_system_type(self, p):
        st = p.data["system_type"]
        if st in {"continuous", "ode", "flow"}:
            classification = "continuous-time dynamical system"
        elif st in {"discrete", "map", "recurrence"}:
            classification = "discrete-time dynamical system"
        else:
            classification = "unknown / needs system evolution rule"
        return self._answer("classify_system_type", "Classified system by time model.", {"classification": classification}, 0.95), [Step("flows vs maps", classification)]

    def _solve_orbit_map(self, p):
        orbit = self._iterate(p.data["expression"], p.data["x0"], p.data["steps"], p.data["parameters"])
        return self._answer("orbit_map", "Generated 1D map orbit.", {"orbit": orbit, "final": orbit[-1]}, 0.98), [Step("x[n+1]=f(x[n])", str(orbit))]

    def _solve_fixed_points_map(self, p):
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expression"], "x", p.data["parameters"])
        roots = sp.solve(sp.Eq(expr, x), x)
        return self._answer("fixed_points_map", "Solved f(x)=x.", {"fixed_points": [str(r) for r in roots]}, 0.96), [Step("f(x)=x", str(roots))]

    def _solve_fixed_point_stability_map(self, p):
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["expression"], "x", p.data["parameters"])
        derivative = sp.diff(expr, x)
        slope = float(sp.N(derivative.subs({x: p.data["point"], **self._sym_subs(p.data["parameters"])})))
        if abs(slope) < 1 - self.EPSILON:
            stability = "asymptotically stable"
        elif abs(slope) > 1 + self.EPSILON:
            stability = "unstable"
        else:
            stability = "marginal / nonhyperbolic"
        return self._answer("fixed_point_stability_map", "Used |f'(x*)| vs 1.", {"slope": slope, "stability": stability}, 0.96), [Step("|f'(x*)|<1 stable", stability)]

    def _solve_equilibria_ode(self, p):
        y = sp.Symbol("y")
        expr = self._to_expr(p.data["expression"], "y", p.data["parameters"])
        roots = sp.solve(sp.Eq(expr, 0), y)
        return self._answer("equilibria_ode", "Solved f(y)=0.", {"equilibria": [str(r) for r in roots]}, 0.97), [Step("y'=f(y)=0", str(roots))]

    def _solve_equilibrium_stability_ode(self, p):
        y = sp.Symbol("y")
        expr = self._to_expr(p.data["expression"], "y", p.data["parameters"])
        derivative = sp.diff(expr, y)
        slope = float(sp.N(derivative.subs({y: p.data["point"], **self._sym_subs(p.data["parameters"])})))
        if slope < -self.EPSILON:
            stability = "stable"
        elif slope > self.EPSILON:
            stability = "unstable"
        else:
            stability = "nonhyperbolic / inconclusive"
        return self._answer("equilibrium_stability_ode", "Used sign of f'(y*).", {"slope": slope, "stability": stability}, 0.96), [Step("f'(y*)<0 stable", stability)]

    def _solve_trace_determinant_stability(self, p):
        trace = p.data["trace"]
        det = p.data["determinant"]
        disc = trace * trace - 4 * det
        if det < 0:
            classification = "saddle (unstable)"
            stable = False
        elif det > 0 and trace < 0:
            classification = "stable node/focus"
            stable = True
        elif det > 0 and trace > 0:
            classification = "unstable node/focus"
            stable = False
        elif det > 0 and math.isclose(trace, 0.0, abs_tol=1e-12):
            classification = "center or marginal case"
            stable = False
        else:
            classification = "degenerate / needs more analysis"
            stable = False
        return self._answer("trace_determinant_stability", "Trace-determinant classification.", {"stable": stable, "classification": classification, "discriminant": disc}, 0.95), [Step("det/trace plane", classification)]

    def _solve_eigenvalue_stability(self, p):
        eigs = p.data["eigenvalues"]
        max_real = max(eigs)
        if all(v < -self.EPSILON for v in eigs):
            classification = "asymptotically stable"
            stable = True
        elif any(v > self.EPSILON for v in eigs):
            classification = "unstable"
            stable = False
        else:
            classification = "marginal / inconclusive"
            stable = False
        return self._answer("eigenvalue_stability", "Continuous-time eigenvalue stability.", {"stable": stable, "classification": classification, "max_real_part": max_real}, 0.95), [Step("Re(λ)<0 for all λ", classification)]

    def _solve_logistic_map(self, p):
        r, x = p.data["r"], p.data["x0"]
        orbit = [x]
        for _ in range(p.data["steps"]):
            x = r * x * (1 - x)
            orbit.append(x)
        return self._answer("logistic_map", "Iterated logistic map.", {"orbit": orbit, "final": orbit[-1]}, 0.98), [Step("x[n+1]=r*x[n]*(1-x[n])", str(orbit))]

    def _solve_logistic_fixed_points(self, p):
        r = p.data["r"]
        fixed = [0.0]
        if not math.isclose(r, 0.0, abs_tol=1e-12):
            fixed.append((r - 1) / r)
        return self._answer("logistic_fixed_points", "Logistic fixed points.", {"fixed_points": fixed}, 0.99), [Step("solve x=r*x*(1-x)", str(fixed))]

    def _solve_logistic_stability(self, p):
        r = p.data["r"]
        zero_stable = abs(r) < 1 - self.EPSILON
        nonzero_stable = False
        if not math.isclose(r, 0.0, abs_tol=1e-12):
            x_star = (r - 1) / r
            slope = r * (1 - 2 * x_star)
            nonzero_stable = abs(slope) < 1 - self.EPSILON
        if 1 < r <= 3 + self.EPSILON:
            classification = "nonzero fixed point asymptotically stable"
        elif r > 3:
            classification = "nonzero fixed point unstable; periodic/chaotic behavior may occur"
        else:
            classification = "outside standard positive-r logistic regime"
        return self._answer("logistic_stability", "Logistic stability summary.", {
            "zero_fixed_point_stable": zero_stable,
            "nonzero_fixed_point_stable": nonzero_stable,
            "classification": classification,
        }, 0.96), [Step("f'(x)=r(1-2x)", classification)]

    def _solve_lyapunov_logistic(self, p):
        r, x = p.data["r"], p.data["x0"]
        total = 0.0
        used = 0
        for _ in range(p.data["steps"]):
            derivative = abs(r * (1 - 2 * x))
            if derivative > self.EPSILON:
                total += math.log(derivative)
                used += 1
            x = r * x * (1 - x)
        exponent = total / used if used else float("-inf")
        if exponent > 0:
            classification = "sensitive / chaotic tendency"
        elif exponent < 0:
            classification = "contracting / regular tendency"
        else:
            classification = "marginal"
        return self._answer("lyapunov_logistic", "Estimated Lyapunov exponent.", {"lyapunov": exponent, "classification": classification}, 0.92), [Step("avg log|f'(x_n)|", str(exponent))]

    def _solve_cobweb_iteration(self, p):
        orbit = self._iterate(p.data["expression"], p.data["x0"], p.data["steps"], p.data["parameters"])
        segments = []
        for i in range(len(orbit) - 1):
            segments.append({"vertical": [orbit[i], orbit[i + 1]], "horizontal": [orbit[i + 1], orbit[i + 1]]})
        return self._answer("cobweb_iteration", "Cobweb iteration data.", {"orbit": orbit, "segments": segments}, 0.94), [Step("alternate vertical/diagonal", str(orbit))]

    def _solve_logistic_bifurcation_regime(self, p):
        r = p.data["r"]
        if r <= 1:
            regime = "monotonic decay to 0"
        elif r <= 3:
            regime = "stable nonzero fixed point"
        elif r <= 3.4495:
            regime = "period-2"
        elif r <= 3.5441:
            regime = "period-4"
        elif r < 3.56995:
            regime = "further period-doubling cascade"
        elif r <= 4:
            regime = "chaotic with periodic windows"
        else:
            regime = "outside standard [0,4] logistic regime"
        return self._answer("logistic_bifurcation_regime", "Identified logistic regime.", {"regime": regime, "r": r}, 0.93), [Step("regime by r interval", regime)]

    def _solve_contraction_check(self, p):
        L = p.data["lipschitz"]
        contraction = L < 1 - self.EPSILON
        return self._answer("contraction_check", "Checked Lipschitz < 1.", {"contraction": contraction, "lipschitz": L}, 0.99), [Step("L<1", str(contraction))]

    def _solve_invariant_interval(self, p):
        lower, upper = p.data["lower"], p.data["upper"]
        if upper <= lower:
            raise ValueError("upper must be > lower.")
        f = self._lambdify(p.data["expression"], "x", p.data["parameters"])
        samples = p.data["samples"]
        images = []
        for i in range(samples + 1):
            x = lower + (upper - lower) * i / samples
            images.append(f(x))
        invariant = all(lower - self.EPSILON <= v <= upper + self.EPSILON for v in images)
        return self._answer("invariant_interval_sample_check", "Sampled image set vs interval.", {"invariant_on_samples": invariant, "samples": images}, 0.92), [Step("f([a,b]) ⊆ [a,b] on sample grid", str(invariant))]

    def _solve_phase_line_signs(self, p):
        f = self._lambdify(p.data["expression"], "y", p.data["parameters"])
        results = []
        for point in p.data["points"]:
            v = f(point)
            if v > self.EPSILON:
                direction = "increasing/right"
            elif v < -self.EPSILON:
                direction = "decreasing/left"
            else:
                direction = "equilibrium/zero"
            results.append({"point": point, "f": v, "direction": direction})
        return self._answer("phase_line_signs", "Computed phase-line signs.", {"signs": results}, 0.96), [Step("sign of f(y)", str(results))]

    # ----- verification ----------------------------------------------

    def _expected_value(self, p):
        d = p.data
        if p.kind == "logistic_fixed_points":
            fixed = [0.0]
            if not math.isclose(d["r"], 0.0, abs_tol=1e-12):
                fixed.append((d["r"] - 1) / d["r"])
            return {"key": "fixed_points", "value": fixed}
        if p.kind == "contraction_check":
            return {"key": "contraction", "value": d["lipschitz"] < 1 - self.EPSILON}
        if p.kind == "trace_determinant_stability":
            stable = d["determinant"] > 0 and d["trace"] < 0
            return {"key": "stable", "value": stable}
        if p.kind == "eigenvalue_stability":
            stable = all(v < -self.EPSILON for v in d["eigenvalues"])
            return {"key": "stable", "value": stable}
        return None

    # ----- helpers ---------------------------------------------------

    def _answer(self, topic, conclusion, result, confidence):
        return DynamicalSystemsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "1D maps use variable x; scalar autonomous ODEs use variable y.",
                "Discrete stability uses |f'(x*)|<1.",
                "Continuous stability uses sign of f'(y*) or eigenvalue real parts.",
                "Parameters are extracted as 'name value' tokens.",
                "Trace-determinant classification applies to 2D continuous linear systems.",
                "Lyapunov estimate is finite-sample and may differ from the true limit.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Jacobian linearization, Poincaré sections, return maps, Floquet analysis, "
                "homoclinic/heteroclinic orbits, basins of attraction, or full bifurcation diagrams."
            ],
        )

    def _coerce(self, problem):
        if isinstance(problem, DynamicalSystemsProblem):
            return problem
        return DynamicalSystemsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind, raw, data):
        return DynamicalSystemsProblem(kind=kind, raw_query=raw, data=data).__dict__

    def _iterate(self, expression, x0, steps, parameters):
        f = self._lambdify(expression, "x", parameters)
        x = x0
        orbit = [x]
        for _ in range(steps):
            x = f(x)
            orbit.append(x)
        return orbit

    def _lambdify(self, expression, var_name, parameters):
        var = sp.Symbol(var_name)
        expr = self._to_expr(expression, var_name, parameters)
        return sp.lambdify(var, expr.subs(self._sym_subs(parameters)), "math")

    def _to_expr(self, expression, var_name, parameters):
        var = sp.Symbol(var_name)
        local_dict: dict[str, Any] = {
            var_name: var,
            "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
            "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
            "pi": sp.pi, "e": sp.E,
        }
        for name in parameters:
            local_dict[name] = sp.Symbol(name)
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _sym_subs(parameters):
        return {sp.Symbol(name): value for name, value in parameters.items()}

    @staticmethod
    def _normalize(query):
        return " ".join(
            query.lower()
            .strip()
            .replace("dynamical-systems", "dynamical systems")
            .replace("fixed-point", "fixed point")
            .replace("phase-line", "phase line")
            .replace("trace-determinant", "trace determinant")
            .split()
        )

    @staticmethod
    def _after(raw, phrase):
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find phrase: {phrase}")
        expr = raw[idx + len(phrase):].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _between(raw, start, end):
        low = raw.lower()
        s = low.find(start.lower())
        if s == -1:
            raise ValueError(f"Could not find start phrase: {start}")
        e = low.find(end.lower(), s + len(start))
        if e == -1 or e <= s:
            raise ValueError(f"Could not find end phrase: {end}")
        expr = raw[s + len(start):e].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _num(query, anchors, default=None):
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _pos(cls, query, anchors, default=None):
        v = cls._num(query, anchors, default=default)
        if v <= 0:
            raise ValueError(f"Value after {anchors} must be positive.")
        return v

    @classmethod
    def _nonneg(cls, query, anchors, default=None):
        v = cls._num(query, anchors, default=default)
        if v < 0:
            raise ValueError(f"Value after {anchors} must be non-negative.")
        return v

    @staticmethod
    def _vec_after(query, phrase):
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = query[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric values found after {phrase}.")
        return [int(v) if v.is_integer() else v for v in values]

    @staticmethod
    def _word_after(query, phrase, default=""):
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)", query)
        return match.group(1) if match else default

    @staticmethod
    def _params(query):
        reserved = {
            "x0", "steps", "n", "point", "trace", "determinant", "det",
            "lower", "upper", "samples", "lipschitz", "l",
            "expression", "map", "ode", "points", "eigenvalues", "type",
            "fixed", "stability", "logistic", "phase", "line", "interval",
            "bifurcation", "cobweb", "lyapunov", "orbit", "equilibrium",
            "system", "classify", "contraction", "check", "eigen",
            "invariant",
        }
        params = {}
        for name, value in re.findall(r"\b([a-zA-Z]\w*)\b\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query):
            if name not in reserved:
                params[name] = float(value)
        return params

    @staticmethod
    def _topic(query):
        mapping = {
            "dynamical systems": "dynamical_systems",
            "dynamical system": "dynamical_systems",
            "phase space": "phase_space",
            "state space": "state_space",
            "fixed point": "fixed_point",
            "equilibrium": "equilibrium",
            "stability": "stability",
            "orbit": "orbit",
            "logistic": "logistic_map",
            "lyapunov": "lyapunov_exponent",
            "cobweb": "cobweb_diagram",
            "bifurcation": "bifurcation",
            "contraction": "contraction_mapping",
            "invariant": "invariant_set",
            "phase line": "phase_line",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "dynamical_systems"

    @staticmethod
    def _close(actual, expected, tol=1e-8):
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual, expected, tol=1e-8):
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

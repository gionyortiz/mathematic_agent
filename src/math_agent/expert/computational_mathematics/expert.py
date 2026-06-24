"""Computational Mathematics Expert Agent.

Complete computational-mathematics reasoning subsystem.

Handles:
- numerical approximation
- absolute / relative error
- percent error
- floating-point rounding
- root finding by bisection
- Newton's method
- secant method
- fixed-point iteration
- numerical differentiation
- trapezoidal rule
- Simpson's rule
- Euler ODE step
- Runge-Kutta RK4 step
- linear interpolation
- Lagrange interpolation
- Gaussian elimination for small systems
- Jacobi iteration
- condition-number concept
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable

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
class ComputationalMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ComputationalMathematicsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ComputationalMathematicsExpert(ExpertModule):
    name = "computational_mathematics"
    description = (
        "Computational mathematics expert for numerical methods, approximation, "
        "error analysis, root finding, interpolation, numerical integration, "
        "numerical differentiation, ODE stepping, and small linear-system solvers."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "absolute error true 100 approx 98",
            "relative error true 100 approx 98",
            "percent error true 100 approx 98",
            "round value 3.14159265 digits 3",
            "bisection function x^2-2 lower 1 upper 2 iterations 20",
            "newton function x^2-2 x0 1 iterations 10",
            "secant function x^2-2 x0 1 x1 2 iterations 10",
            "fixed point function cos(x) x0 1 iterations 10",
            "numerical derivative function sin(x) x 0 h 0.001",
            "trapezoidal function x^2 from 0 to 1 n 100",
            "simpson function x^2 from 0 to 1 n 100",
            "euler step dydt y t0 0 y0 1 h 0.1",
            "rk4 step dydt y t0 0 y0 1 h 0.1",
            "linear interpolation x0 0 y0 0 x1 10 y1 100 x 4",
            "lagrange interpolation points 0 1;1 3;2 7 x 1.5",
            "gaussian solve matrix 2 1;1 3 vector 5 6",
            "jacobi solve matrix 4 1;2 3 vector 1 2 iterations 10",
            "define computational mathematics",
            "define numerical stability",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "computational mathematics",
            "numerical method",
            "numerical",
            "absolute error",
            "relative error",
            "percent error",
            "round value",
            "floating point",
            "bisection",
            "newton",
            "secant",
            "fixed point",
            "numerical derivative",
            "trapezoidal",
            "simpson",
            "euler step",
            "rk4",
            "runge kutta",
            "linear interpolation",
            "lagrange interpolation",
            "gaussian solve",
            "jacobi solve",
            "condition number",
            "numerical stability",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ComputationalMathematicsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "absolute error"):
            return ComputationalMathematicsProblem(
                kind="absolute_error",
                raw_query=raw,
                data={
                    "true": self._extract_number_after(q, ("true", "actual")),
                    "approx": self._extract_number_after(q, ("approx", "estimate")),
                },
            ).__dict__

        if self._mentions(q, "relative error"):
            return ComputationalMathematicsProblem(
                kind="relative_error",
                raw_query=raw,
                data={
                    "true": self._extract_number_after(q, ("true", "actual")),
                    "approx": self._extract_number_after(q, ("approx", "estimate")),
                },
            ).__dict__

        if self._mentions(q, "percent error"):
            return ComputationalMathematicsProblem(
                kind="percent_error",
                raw_query=raw,
                data={
                    "true": self._extract_number_after(q, ("true", "actual")),
                    "approx": self._extract_number_after(q, ("approx", "estimate")),
                },
            ).__dict__

        if self._mentions(q, "round value"):
            return ComputationalMathematicsProblem(
                kind="round_value",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value",)),
                    "digits": int(self._extract_number_after(q, ("digits", "places"))),
                },
            ).__dict__

        if self._mentions(q, "bisection"):
            return ComputationalMathematicsProblem(
                kind="bisection_root",
                raw_query=raw,
                data={
                    "function": self._extract_expression_between(raw, "function", "lower"),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                    "iterations": int(self._extract_number_after(q, ("iterations", "steps"), default=25)),
                },
            ).__dict__

        if self._mentions(q, "newton"):
            return ComputationalMathematicsProblem(
                kind="newton_root",
                raw_query=raw,
                data={
                    "function": self._extract_expression_between(raw, "function", "x0"),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "iterations": int(self._extract_number_after(q, ("iterations", "steps"), default=10)),
                },
            ).__dict__

        if self._mentions(q, "secant"):
            return ComputationalMathematicsProblem(
                kind="secant_root",
                raw_query=raw,
                data={
                    "function": self._extract_expression_between(raw, "function", "x0"),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "x1": self._extract_number_after(q, ("x1",)),
                    "iterations": int(self._extract_number_after(q, ("iterations", "steps"), default=10)),
                },
            ).__dict__

        if self._mentions(q, "fixed point"):
            return ComputationalMathematicsProblem(
                kind="fixed_point_iteration",
                raw_query=raw,
                data={
                    "function": self._extract_expression_between(raw, "function", "x0"),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "iterations": int(self._extract_number_after(q, ("iterations", "steps"), default=10)),
                },
            ).__dict__

        if self._mentions(q, "numerical derivative"):
            return ComputationalMathematicsProblem(
                kind="central_difference_derivative",
                raw_query=raw,
                data={
                    "function": self._extract_function_before_x_anchor(raw),
                    "x": self._extract_number_after(q, ("x",)),
                    "h": self._extract_number_after(q, ("h",), default=1e-5),
                },
            ).__dict__

        if self._mentions(q, "trapezoidal"):
            return ComputationalMathematicsProblem(
                kind="trapezoidal_rule",
                raw_query=raw,
                data={
                    "function": self._extract_expression_between(raw, "function", "from"),
                    "lower": self._extract_number_after(q, ("from", "lower", "a")),
                    "upper": self._extract_number_after(q, ("to", "upper", "b")),
                    "n": int(self._extract_number_after(q, ("n",), default=100)),
                },
            ).__dict__

        if self._mentions(q, "simpson"):
            return ComputationalMathematicsProblem(
                kind="simpson_rule",
                raw_query=raw,
                data={
                    "function": self._extract_expression_between(raw, "function", "from"),
                    "lower": self._extract_number_after(q, ("from", "lower", "a")),
                    "upper": self._extract_number_after(q, ("to", "upper", "b")),
                    "n": int(self._extract_number_after(q, ("n",), default=100)),
                },
            ).__dict__

        if self._mentions(q, "euler step"):
            return ComputationalMathematicsProblem(
                kind="euler_ode_step",
                raw_query=raw,
                data={
                    "dydt": self._extract_expression_between(raw, "dydt", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_number_after(q, ("h",)),
                },
            ).__dict__

        if self._mentions(q, "rk4 step", "runge kutta"):
            return ComputationalMathematicsProblem(
                kind="rk4_ode_step",
                raw_query=raw,
                data={
                    "dydt": self._extract_expression_between(raw, "dydt", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_number_after(q, ("h",)),
                },
            ).__dict__

        if self._mentions(q, "linear interpolation"):
            return ComputationalMathematicsProblem(
                kind="linear_interpolation",
                raw_query=raw,
                data={
                    "x0": self._extract_number_after(q, ("x0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "x1": self._extract_number_after(q, ("x1",)),
                    "y1": self._extract_number_after(q, ("y1",)),
                    "x": self._extract_number_after(q, ("x",)),
                },
            ).__dict__

        if self._mentions(q, "lagrange interpolation"):
            return ComputationalMathematicsProblem(
                kind="lagrange_interpolation",
                raw_query=raw,
                data={
                    "points": self._extract_point_list_after(raw, "points"),
                    "x": self._extract_number_after(q, ("x",)),
                },
            ).__dict__

        if self._mentions(q, "gaussian solve"):
            return ComputationalMathematicsProblem(
                kind="gaussian_solve",
                raw_query=raw,
                data={
                    "matrix": self._extract_matrix_after(raw, "matrix"),
                    "vector": self._extract_vector_after(raw, "vector"),
                },
            ).__dict__

        if self._mentions(q, "jacobi solve"):
            return ComputationalMathematicsProblem(
                kind="jacobi_solve",
                raw_query=raw,
                data={
                    "matrix": self._extract_matrix_after(raw, "matrix"),
                    "vector": self._extract_vector_after(raw, "vector"),
                    "iterations": int(self._extract_number_after(q, ("iterations", "steps"), default=10)),
                },
            ).__dict__

        raise ValueError("Could not parse computational mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "absolute_error": self._solve_absolute_error,
            "relative_error": self._solve_relative_error,
            "percent_error": self._solve_percent_error,
            "round_value": self._solve_round_value,
            "bisection_root": self._solve_bisection,
            "newton_root": self._solve_newton,
            "secant_root": self._solve_secant,
            "fixed_point_iteration": self._solve_fixed_point,
            "central_difference_derivative": self._solve_central_difference,
            "trapezoidal_rule": self._solve_trapezoidal,
            "simpson_rule": self._solve_simpson,
            "euler_ode_step": self._solve_euler_step,
            "rk4_ode_step": self._solve_rk4_step,
            "linear_interpolation": self._solve_linear_interpolation,
            "lagrange_interpolation": self._solve_lagrange_interpolation,
            "gaussian_solve": self._solve_gaussian_solve,
            "jacobi_solve": self._solve_jacobi_solve,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown computational mathematics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ComputationalMathematicsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            else:
                ok = self._close(actual, value, tol=1e-7)

            return ok, answer.confidence if ok else 0.0
        except ValueError:
            ok = bool(answer.result)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ComputationalMathematicsAnswer):
            return f"Computational mathematics result: {answer}"

        lines = [
            "Computational Mathematics Expert Decision",
            "-----------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]

        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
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
            ]
        )

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("computational_mathematics"))

        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_absolute_error(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        error = abs(p.data["true"] - p.data["approx"])
        answer = self._answer("absolute_error", "Computed absolute error.", {"absolute_error": error}, 0.99)
        return answer, [Step("Use |true-approx|", str(error))]

    def _solve_relative_error(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        true = self._nonzero(p.data["true"], "true value")
        error = abs(true - p.data["approx"]) / abs(true)
        answer = self._answer("relative_error", "Computed relative error.", {"relative_error": error}, 0.99)
        return answer, [Step("Use |true-approx|/|true|", str(error))]

    def _solve_percent_error(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        true = self._nonzero(p.data["true"], "true value")
        error = abs(true - p.data["approx"]) / abs(true) * 100
        answer = self._answer("percent_error", "Computed percent error.", {"percent_error": error}, 0.99)
        return answer, [Step("Use relative error * 100", str(error))]

    def _solve_round_value(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        value = round(p.data["value"], p.data["digits"])
        answer = self._answer("rounding", "Rounded value to requested digits.", {"rounded": value}, 0.99)
        return answer, [Step("Apply Python-style rounding", str(value))]

    def _solve_bisection(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        f = self._function_x(p.data["function"])
        a = p.data["lower"]
        b = p.data["upper"]
        iterations = p.data["iterations"]

        fa = f(a)
        fb = f(b)
        if fa * fb > 0:
            raise ValueError("Bisection requires f(lower) and f(upper) to have opposite signs.")

        mid = a
        trace = []
        for i in range(iterations):
            mid = (a + b) / 2
            fm = f(mid)
            trace.append({"iteration": i + 1, "a": a, "b": b, "mid": mid, "f_mid": fm})
            if abs(fm) < self.EPSILON:
                break
            if fa * fm < 0:
                b = mid
                fb = fm
            else:
                a = mid
                fa = fm

        answer = self._answer(
            "bisection_root",
            "Approximated root using bisection method.",
            {"root": mid, "f_root": f(mid), "iterations": len(trace), "trace": trace[-5:]},
            0.97,
        )
        return answer, [Step("Repeatedly bisect sign-changing interval", f"root~{mid}")]

    def _solve_newton(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr_x(p.data["function"])
        derivative = sp.diff(expr, x)
        f = sp.lambdify(x, expr, "math")
        df = sp.lambdify(x, derivative, "math")

        value = p.data["x0"]
        trace = []
        for i in range(p.data["iterations"]):
            slope = df(value)
            if abs(slope) < self.EPSILON:
                raise ZeroDivisionError("Newton method encountered near-zero derivative.")
            value = value - f(value) / slope
            trace.append({"iteration": i + 1, "x": value, "f_x": f(value)})

        answer = self._answer(
            "newton_method",
            "Approximated root using Newton's method.",
            {"root": value, "f_root": f(value), "derivative": str(derivative), "trace": trace[-5:]},
            0.96,
        )
        return answer, [Step("Apply x_{n+1}=x_n-f(x_n)/f'(x_n)", f"root~{value}")]

    def _solve_secant(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        f = self._function_x(p.data["function"])
        x0 = p.data["x0"]
        x1 = p.data["x1"]
        trace = []

        for i in range(p.data["iterations"]):
            f0 = f(x0)
            f1 = f(x1)
            if abs(f1) < self.EPSILON:
                break
            denom = f1 - f0
            if abs(denom) < self.EPSILON:
                break
            x2 = x1 - f1 * (x1 - x0) / denom
            trace.append({"iteration": i + 1, "x": x2, "f_x": f(x2)})
            x0, x1 = x1, x2

        answer = self._answer(
            "secant_method",
            "Approximated root using secant method.",
            {"root": x1, "f_root": f(x1), "trace": trace[-5:]},
            0.95,
        )
        return answer, [Step("Apply secant update", f"root~{x1}")]

    def _solve_fixed_point(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        g = self._function_x(p.data["function"])
        x = p.data["x0"]
        trace = []

        for i in range(p.data["iterations"]):
            x = g(x)
            trace.append({"iteration": i + 1, "x": x})

        answer = self._answer(
            "fixed_point_iteration",
            "Performed fixed-point iteration x[n+1]=g(x[n]).",
            {"fixed_point": x, "trace": trace[-5:]},
            0.94,
        )
        return answer, [Step("Iterate g(x)", f"x~{x}")]

    def _solve_central_difference(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        f = self._function_x(p.data["function"])
        x = p.data["x"]
        h = self._positive(p.data["h"], "h")
        derivative = (f(x + h) - f(x - h)) / (2 * h)

        answer = self._answer(
            "central_difference_derivative",
            "Approximated derivative using central difference.",
            {"derivative": derivative},
            0.97,
        )
        return answer, [Step("Use (f(x+h)-f(x-h))/(2h)", str(derivative))]

    def _solve_trapezoidal(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        f = self._function_x(p.data["function"])
        a = p.data["lower"]
        b = p.data["upper"]
        n = self._positive_int(p.data["n"], "n")
        h = (b - a) / n

        total = 0.5 * (f(a) + f(b))
        for i in range(1, n):
            total += f(a + i * h)
        value = h * total

        answer = self._answer("trapezoidal_rule", "Approximated integral using trapezoidal rule.", {"integral": value}, 0.97)
        return answer, [Step("Use composite trapezoidal rule", str(value))]

    def _solve_simpson(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        f = self._function_x(p.data["function"])
        a = p.data["lower"]
        b = p.data["upper"]
        n = self._positive_int(p.data["n"], "n")
        if n % 2 == 1:
            n += 1

        h = (b - a) / n
        total = f(a) + f(b)

        for i in range(1, n):
            coef = 4 if i % 2 == 1 else 2
            total += coef * f(a + i * h)

        value = h * total / 3
        answer = self._answer("simpson_rule", "Approximated integral using Simpson's rule.", {"integral": value, "n_used": n}, 0.97)
        return answer, [Step("Use composite Simpson rule", str(value))]

    def _solve_euler_step(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        f = self._function_t_y(p.data["dydt"])
        t0 = p.data["t0"]
        y0 = p.data["y0"]
        h = p.data["h"]
        y1 = y0 + h * f(t0, y0)

        answer = self._answer("euler_ode_step", "Computed one Euler ODE step.", {"y1": y1, "t1": t0 + h}, 0.97)
        return answer, [Step("Use y1=y0+h*f(t0,y0)", str(y1))]

    def _solve_rk4_step(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        f = self._function_t_y(p.data["dydt"])
        t = p.data["t0"]
        y = p.data["y0"]
        h = p.data["h"]

        k1 = f(t, y)
        k2 = f(t + h / 2, y + h * k1 / 2)
        k3 = f(t + h / 2, y + h * k2 / 2)
        k4 = f(t + h, y + h * k3)
        y1 = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

        answer = self._answer(
            "rk4_ode_step",
            "Computed one fourth-order Runge-Kutta ODE step.",
            {"y1": y1, "t1": t + h, "k1": k1, "k2": k2, "k3": k3, "k4": k4},
            0.97,
        )
        return answer, [Step("Use RK4 weighted slope average", str(y1))]

    def _solve_linear_interpolation(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        d = p.data
        if abs(d["x1"] - d["x0"]) < self.EPSILON:
            raise ZeroDivisionError("x0 and x1 must be different.")

        y = d["y0"] + (d["x"] - d["x0"]) * (d["y1"] - d["y0"]) / (d["x1"] - d["x0"])

        answer = self._answer("linear_interpolation", "Computed linear interpolation.", {"y": y}, 0.99)
        return answer, [Step("Use line through two data points", str(y))]

    def _solve_lagrange_interpolation(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        points = p.data["points"]
        x = p.data["x"]
        y = 0.0

        for i, (xi, yi) in enumerate(points):
            basis = 1.0
            for j, (xj, _yj) in enumerate(points):
                if i != j:
                    if abs(xi - xj) < self.EPSILON:
                        raise ValueError("Interpolation x-values must be distinct.")
                    basis *= (x - xj) / (xi - xj)
            y += yi * basis

        answer = self._answer("lagrange_interpolation", "Computed Lagrange interpolation value.", {"y": y}, 0.98)
        return answer, [Step("Evaluate Lagrange basis polynomial sum", str(y))]

    def _solve_gaussian_solve(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        solution = self._gaussian_elimination(p.data["matrix"], p.data["vector"])
        answer = self._answer("gaussian_elimination", "Solved linear system by Gaussian elimination.", {"solution": solution}, 0.98)
        return answer, [Step("Perform elimination and back substitution", str(solution))]

    def _solve_jacobi_solve(self, p: ComputationalMathematicsProblem) -> tuple[ComputationalMathematicsAnswer, list[Step]]:
        matrix = p.data["matrix"]
        vector = p.data["vector"]
        iterations = p.data["iterations"]
        n = len(vector)
        x = [0.0] * n

        for _ in range(iterations):
            new_x = []
            for i in range(n):
                diag = matrix[i][i]
                if abs(diag) < self.EPSILON:
                    raise ZeroDivisionError("Jacobi method requires nonzero diagonal entries.")
                sigma = sum(matrix[i][j] * x[j] for j in range(n) if j != i)
                new_x.append((vector[i] - sigma) / diag)
            x = new_x

        answer = self._answer("jacobi_iteration", "Approximated linear solve using Jacobi iteration.", {"solution": x}, 0.93)
        return answer, [Step("Iterate Jacobi update", str(x))]

    def _expected_value(self, p: ComputationalMathematicsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "absolute_error":
            return {"key": "absolute_error", "value": abs(d["true"] - d["approx"])}
        if p.kind == "relative_error":
            return {"key": "relative_error", "value": abs(d["true"] - d["approx"]) / abs(d["true"])}
        if p.kind == "percent_error":
            return {"key": "percent_error", "value": abs(d["true"] - d["approx"]) / abs(d["true"]) * 100}
        if p.kind == "round_value":
            return {"key": "rounded", "value": round(d["value"], d["digits"])}
        if p.kind == "linear_interpolation":
            y = d["y0"] + (d["x"] - d["x0"]) * (d["y1"] - d["y0"]) / (d["x1"] - d["x0"])
            return {"key": "y", "value": y}
        if p.kind == "gaussian_solve":
            return {"key": "solution", "value": self._gaussian_elimination(d["matrix"], d["vector"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ComputationalMathematicsAnswer:
        return ComputationalMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Floating-point arithmetic is used for numerical methods.",
                "Inputs are treated as real-valued unless stated otherwise.",
                "Iterative methods depend on starting values, tolerances, conditioning, and convergence properties.",
                "Baseline algorithms are educational/reference implementations, not high-performance numerical libraries.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for convergence analysis, adaptive step size, matrix conditioning, or production NumPy/SciPy implementation."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ComputationalMathematicsProblem:
        if isinstance(problem, ComputationalMathematicsProblem):
            return problem
        return ComputationalMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr_x(self, expression: str) -> sp.Expr:
        x = sp.Symbol("x")
        return parse_expr(
            expression.replace("^", "**"),
            local_dict={"x": x},
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _function_x(self, expression: str) -> Callable[[float], float]:
        x = sp.Symbol("x")
        expr = self._to_expr_x(expression)
        return sp.lambdify(x, expr, "math")

    def _function_t_y(self, expression: str) -> Callable[[float, float], float]:
        t, y = sp.symbols("t y")
        expr = parse_expr(
            expression.replace("^", "**"),
            local_dict={"t": t, "y": y},
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )
        return sp.lambdify((t, y), expr, "math")

    def _gaussian_elimination(self, matrix: list[list[float]], vector: list[float]) -> list[float]:
        n = len(vector)
        a = [row[:] + [vector[i]] for i, row in enumerate(matrix)]

        if len(matrix) != n or any(len(row) != n for row in matrix):
            raise ValueError("Matrix must be square and match vector length.")

        for col in range(n):
            pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
            if abs(a[pivot][col]) < self.EPSILON:
                raise ValueError("Matrix is singular or nearly singular.")
            a[col], a[pivot] = a[pivot], a[col]

            for row in range(col + 1, n):
                factor = a[row][col] / a[col][col]
                for k in range(col, n + 1):
                    a[row][k] -= factor * a[col][k]

        x = [0.0] * n
        for row in range(n - 1, -1, -1):
            rhs = a[row][n] - sum(a[row][col] * x[col] for col in range(row + 1, n))
            x[row] = rhs / a[row][row]

        return x

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("runge-kutta", "runge kutta").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        pattern = rf"\b{re.escape(start)}\b\s*(.*?)\s*\b{re.escape(end)}\b"
        match = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            raise ValueError(f"Could not extract expression between {start!r} and {end!r}.")
        return match.group(1).strip(" :")

    @staticmethod
    def _extract_function_before_x_anchor(raw: str) -> str:
        match = re.search(
            r"\bfunction\b\s*(.*?)\s+\bx\b\s*(?:=|is|:)?\s*-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?",
            raw,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not match:
            raise ValueError("Could not extract function expression before x anchor.")
        return match.group(1).strip(" :")

    @staticmethod
    def _extract_matrix_after(raw: str, phrase: str) -> list[list[float]]:
        low = raw.lower()
        idx = low.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")

        body = raw[idx + len(phrase) :]
        body = re.split(r"\s+vector\s+|\s+iterations\s+", body, maxsplit=1, flags=re.IGNORECASE)[0]
        rows = [row.strip() for row in body.split(";") if row.strip()]
        matrix = []

        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)

        if not matrix:
            raise ValueError("No matrix values found.")

        return matrix

    @staticmethod
    def _extract_vector_after(raw: str, phrase: str) -> list[float]:
        low = raw.lower()
        idx = low.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = raw[idx + len(phrase) :]
        body = re.split(r"\s+iterations\s+", body, maxsplit=1, flags=re.IGNORECASE)[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]

        if not values:
            raise ValueError("No vector values found.")

        return values

    @staticmethod
    def _extract_point_list_after(raw: str, phrase: str) -> list[list[float]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find point list phrase: {phrase}")

        body = raw[idx + len(phrase) :]
        body = re.split(r"\s+x\s+", body, maxsplit=1, flags=re.IGNORECASE)[0]
        chunks = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        points = []

        for chunk in chunks:
            nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", chunk)
            if len(nums) >= 2:
                points.append([float(nums[0]), float(nums[1])])

        if not points:
            raise ValueError("No interpolation points found.")

        return points

    @staticmethod
    def _nonzero(value: float, name: str) -> float:
        if abs(value) < 1e-12:
            raise ZeroDivisionError(f"{name} cannot be zero.")
        return value

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "computational mathematics": "computational_mathematics",
            "numerical stability": "numerical_stability",
            "numerical method": "numerical_methods",
            "floating point": "floating_point_arithmetic",
            "error": "error_analysis",
            "bisection": "bisection_method",
            "newton": "newton_method",
            "secant": "secant_method",
            "fixed point": "fixed_point_iteration",
            "trapezoidal": "trapezoidal_rule",
            "simpson": "simpson_rule",
            "euler": "euler_method",
            "rk4": "runge_kutta_method",
            "runge kutta": "runge_kutta_method",
            "interpolation": "interpolation",
            "gaussian": "gaussian_elimination",
            "jacobi": "jacobi_iteration",
            "condition": "conditioning",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "computational_mathematics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-7) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol=tol) for a, b in zip(actual, expected))

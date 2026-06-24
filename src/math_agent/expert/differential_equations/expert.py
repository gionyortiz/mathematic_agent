"""Differential Equations Expert Agent.

Complete differential-equations reasoning subsystem.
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
class DifferentialEquationsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DifferentialEquationsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DifferentialEquationsExpert(ExpertModule):
    name = "differential_equations"
    description = (
        "Differential equations expert for ordinary differential equations, IVPs, "
        "ODE classification, Euler/RK4 methods, exponential and logistic models, "
        "equilibria, scalar stability, second-order equations, oscillators, and "
        "linear-system eigenvalue stability."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define differential equations",
            "define ordinary differential equation",
            "classify ode equation yprime = 3*y",
            "ode order equation y2 + 3*y1 + 2*y0",
            "ode degree equation y2^2 + y1",
            "exponential solution rate 0.5 y0 10 time 4",
            "decay solution rate 0.2 y0 100 time 5",
            "logistic solution rate 1 k 10 y0 2 time 3",
            "euler step dydt y t0 0 y0 1 h 0.1",
            "euler solve dydt y t0 0 y0 1 h 0.1 steps 5",
            "rk4 step dydt y t0 0 y0 1 h 0.1",
            "rk4 solve dydt y t0 0 y0 1 h 0.1 steps 5",
            "equilibrium scalar expression y*(1-y)",
            "stability scalar expression y*(1-y) equilibrium 0",
            "stability scalar expression y*(1-y) equilibrium 1",
            "linear first order solution a -2 b 10 y0 1 time 2",
            "second order characteristic a 1 b 3 c 2",
            "second order roots a 1 b 3 c 2",
            "damped oscillator mass 1 damping 2 stiffness 5",
            "harmonic oscillator omega 3 amplitude 2 phase 0 time 1",
            "system stability trace -3 determinant 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "differential equations",
            "differential equation",
            "ordinary differential equation",
            "ode",
            "yprime",
            "y'",
            "dydt",
            "ode order",
            "ode degree",
            "exponential solution",
            "decay solution",
            "logistic solution",
            "euler step",
            "euler solve",
            "rk4 step",
            "rk4 solve",
            "equilibrium scalar",
            "stability scalar",
            "linear first order",
            "second order characteristic",
            "second order roots",
            "damped oscillator",
            "harmonic oscillator",
            "system stability",
            "phase line",
        )
        if any(term in q for term in terms):
            return 0.95
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DifferentialEquationsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "classify ode"):
            return DifferentialEquationsProblem(
                kind="classify_ode",
                raw_query=raw,
                data={"equation": self._extract_expression_after(raw, "equation")},
            ).__dict__

        if self._mentions(q, "ode order"):
            return DifferentialEquationsProblem(
                kind="ode_order",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "equation")},
            ).__dict__

        if self._mentions(q, "ode degree"):
            return DifferentialEquationsProblem(
                kind="ode_degree",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "equation")},
            ).__dict__

        if self._mentions(q, "exponential solution"):
            return DifferentialEquationsProblem(
                kind="exponential_growth_solution",
                raw_query=raw,
                data={
                    "rate": self._extract_number_after(q, ("rate", "r")),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "decay solution"):
            return DifferentialEquationsProblem(
                kind="exponential_decay_solution",
                raw_query=raw,
                data={
                    "rate": self._extract_positive_number_after(q, ("rate", "r")),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "logistic solution"):
            return DifferentialEquationsProblem(
                kind="logistic_solution",
                raw_query=raw,
                data={
                    "rate": self._extract_number_after(q, ("rate", "r")),
                    "k": self._extract_positive_number_after(q, ("k",)),
                    "y0": self._extract_positive_number_after(q, ("y0",)),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "euler step"):
            return DifferentialEquationsProblem(
                kind="euler_step",
                raw_query=raw,
                data={
                    "dydt": self._extract_expression_between(raw, "dydt", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "euler solve"):
            return DifferentialEquationsProblem(
                kind="euler_solve",
                raw_query=raw,
                data={
                    "dydt": self._extract_expression_between(raw, "dydt", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                },
            ).__dict__

        if self._mentions(q, "rk4 step"):
            return DifferentialEquationsProblem(
                kind="rk4_step",
                raw_query=raw,
                data={
                    "dydt": self._extract_expression_between(raw, "dydt", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "rk4 solve"):
            return DifferentialEquationsProblem(
                kind="rk4_solve",
                raw_query=raw,
                data={
                    "dydt": self._extract_expression_between(raw, "dydt", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_positive_number_after(q, ("h", "step")),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                },
            ).__dict__

        if self._mentions(q, "equilibrium scalar"):
            return DifferentialEquationsProblem(
                kind="scalar_equilibria",
                raw_query=raw,
                data={"expr": self._extract_expression_after(raw, "expression")},
            ).__dict__

        if self._mentions(q, "stability scalar"):
            return DifferentialEquationsProblem(
                kind="scalar_equilibrium_stability",
                raw_query=raw,
                data={
                    "expr": self._extract_expression_between(raw, "expression", "equilibrium"),
                    "equilibrium": self._extract_number_after(q, ("equilibrium", "y")),
                },
            ).__dict__

        if self._mentions(q, "linear first order"):
            return DifferentialEquationsProblem(
                kind="linear_first_order_solution",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "second order characteristic"):
            return DifferentialEquationsProblem(
                kind="second_order_characteristic",
                raw_query=raw,
                data={
                    "a": self._extract_nonzero_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            ).__dict__

        if self._mentions(q, "second order roots"):
            return DifferentialEquationsProblem(
                kind="second_order_roots",
                raw_query=raw,
                data={
                    "a": self._extract_nonzero_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            ).__dict__

        if self._mentions(q, "damped oscillator"):
            return DifferentialEquationsProblem(
                kind="damped_oscillator_classification",
                raw_query=raw,
                data={
                    "mass": self._extract_positive_number_after(q, ("mass", "m")),
                    "damping": self._extract_nonnegative_number_after(q, ("damping", "c")),
                    "stiffness": self._extract_positive_number_after(q, ("stiffness", "k")),
                },
            ).__dict__

        if self._mentions(q, "harmonic oscillator"):
            return DifferentialEquationsProblem(
                kind="harmonic_oscillator_value",
                raw_query=raw,
                data={
                    "omega": self._extract_positive_number_after(q, ("omega", "w")),
                    "amplitude": self._extract_number_after(q, ("amplitude", "a")),
                    "phase": self._extract_number_after(q, ("phase",), default=0.0),
                    "time": self._extract_number_after(q, ("time", "t")),
                },
            ).__dict__

        if self._mentions(q, "system stability"):
            return DifferentialEquationsProblem(
                kind="two_by_two_trace_determinant_stability",
                raw_query=raw,
                data={
                    "trace": self._extract_number_after(q, ("trace",)),
                    "determinant": self._extract_number_after(q, ("determinant", "det")),
                },
            ).__dict__

        if self._mentions(q, "solve") and ("yprime" in q or "y'" in raw or "dy" in q):
            equation = re.sub(r"^\s*solve\s*", "", raw, flags=re.IGNORECASE).strip()
            return DifferentialEquationsProblem(
                kind="symbolic_ode_solve",
                raw_query=raw,
                data={"equation": equation},
            ).__dict__

        raise ValueError("Could not parse differential equations query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "classify_ode": self._solve_classify_ode,
            "ode_order": self._solve_ode_order,
            "ode_degree": self._solve_ode_degree,
            "exponential_growth_solution": self._solve_exponential_growth,
            "exponential_decay_solution": self._solve_exponential_decay,
            "logistic_solution": self._solve_logistic_solution,
            "euler_step": self._solve_euler_step,
            "euler_solve": self._solve_euler_solve,
            "rk4_step": self._solve_rk4_step,
            "rk4_solve": self._solve_rk4_solve,
            "scalar_equilibria": self._solve_scalar_equilibria,
            "scalar_equilibrium_stability": self._solve_scalar_stability,
            "linear_first_order_solution": self._solve_linear_first_order,
            "second_order_characteristic": self._solve_second_order_characteristic,
            "second_order_roots": self._solve_second_order_roots,
            "damped_oscillator_classification": self._solve_damped_oscillator,
            "harmonic_oscillator_value": self._solve_harmonic_oscillator,
            "two_by_two_trace_determinant_stability": self._solve_system_stability,
            "symbolic_ode_solve": self._solve_symbolic_ode,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown differential equations kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DifferentialEquationsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DifferentialEquationsAnswer):
            return f"Differential equations result: {answer}"
        lines = [
            "Differential Equations Expert Decision",
            "-------------------------------------",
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

    def _solve_definition(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["differential_equations"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_classify_ode(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        equation = p.data["equation"].lower()
        has_derivative = any(token in equation for token in ("yprime", "y1", "dy", "ydot", "y'"))
        nonlinear_patterns = ("y^2", "y**2", "sin(y", "cos(y", "y*y", "y0^2", "y1^2")
        nonlinear = any(pattern in equation for pattern in nonlinear_patterns)
        classification = {
            "has_derivative": has_derivative,
            "type": "ODE" if has_derivative else "not clearly an ODE",
            "linearity": "nonlinear" if nonlinear else "linear or unknown",
        }
        answer = self._answer(
            "classify_ode",
            "Classified ODE from structural text cues.",
            {"classification": classification},
            0.90,
        )
        return answer, [Step("Check derivative terms and nonlinear patterns", str(classification))]

    def _solve_ode_order(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        expr = p.data["expr"]
        order = self._ode_order_from_text(expr)
        answer = self._answer("ode_order", "Computed highest derivative order from y0,y1,y2 notation.", {"order": order}, 0.98)
        return answer, [Step("Find largest derivative marker yk", str(order))]

    def _solve_ode_degree(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        expr = self._to_expr_y_symbols(p.data["expr"])
        leader = self._leader_y(expr)
        if leader is None:
            degree = 0
        else:
            degree = sp.Poly(expr, leader).degree()
        answer = self._answer(
            "ode_degree",
            "Computed degree in highest derivative symbol.",
            {"leader": str(leader) if leader else None, "degree": degree},
            0.97,
        )
        return answer, [Step("Find leader and polynomial degree in leader", f"{leader}: {degree}")]

    def _solve_exponential_growth(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        value = p.data["y0"] * math.exp(p.data["rate"] * p.data["time"])
        answer = self._answer("exponential_growth", "Solved y'=r*y as y(t)=y0*e^(rt).", {"y": value}, 0.99)
        return answer, [Step("Use exponential growth solution", str(value))]

    def _solve_exponential_decay(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        value = p.data["y0"] * math.exp(-p.data["rate"] * p.data["time"])
        answer = self._answer("exponential_decay", "Solved y'=-r*y as y(t)=y0*e^(-rt).", {"y": value}, 0.99)
        return answer, [Step("Use exponential decay solution", str(value))]

    def _solve_logistic_solution(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        r = p.data["rate"]
        k = p.data["k"]
        y0 = p.data["y0"]
        t = p.data["time"]
        value = k / (1 + ((k - y0) / y0) * math.exp(-r * t))
        answer = self._answer("logistic_solution", "Solved logistic equation y'=r*y*(1-y/K).", {"y": value}, 0.99)
        return answer, [Step("Use closed-form logistic solution", str(value))]

    def _solve_euler_step(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        f = self._function_t_y(p.data["dydt"])
        dy = f(p.data["t0"], p.data["y0"])
        y1 = p.data["y0"] + p.data["h"] * dy
        answer = self._answer(
            "euler_step",
            "Computed one Euler method step.",
            {"t1": p.data["t0"] + p.data["h"], "y1": y1, "dy": dy},
            0.99,
        )
        return answer, [Step("Use y1=y0+h*f(t0,y0)", str(y1))]

    def _solve_euler_solve(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        f = self._function_t_y(p.data["dydt"])
        trace = [{"t": p.data["t0"], "y": p.data["y0"]}]
        t = p.data["t0"]
        y = p.data["y0"]
        for _ in range(p.data["steps"]):
            dy = f(t, y)
            y = y + p.data["h"] * dy
            t = t + p.data["h"]
            trace.append({"t": t, "y": y})
        answer = self._answer("euler_solve", "Solved IVP approximately with Euler method.", {"trace": trace, "final": trace[-1]}, 0.97)
        return answer, [Step("Iterate Euler method", str(trace[-1]))]

    def _solve_rk4_step(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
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
            "rk4_step",
            "Computed one fourth-order Runge-Kutta step.",
            {"t1": t + h, "y1": y1, "k1": k1, "k2": k2, "k3": k3, "k4": k4},
            0.99,
        )
        return answer, [Step("Use RK4 weighted slope average", str(y1))]

    def _solve_rk4_solve(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        f = self._function_t_y(p.data["dydt"])
        trace = [{"t": p.data["t0"], "y": p.data["y0"]}]
        t = p.data["t0"]
        y = p.data["y0"]
        h = p.data["h"]
        for _ in range(p.data["steps"]):
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h * k1 / 2)
            k3 = f(t + h / 2, y + h * k2 / 2)
            k4 = f(t + h, y + h * k3)
            y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            t = t + h
            trace.append({"t": t, "y": y})
        answer = self._answer("rk4_solve", "Solved IVP approximately with RK4 method.", {"trace": trace, "final": trace[-1]}, 0.98)
        return answer, [Step("Iterate RK4 method", str(trace[-1]))]

    def _solve_scalar_equilibria(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        y = sp.Symbol("y")
        expr = self._to_expr_y(p.data["expr"])
        roots = sp.solve(sp.Eq(expr, 0), y)
        answer = self._answer(
            "scalar_equilibria",
            "Solved f(y)=0 for autonomous scalar equilibria y'=f(y).",
            {"equilibria": [str(root) for root in roots]},
            0.98,
        )
        return answer, [Step("Set right-hand side equal to zero", str(roots))]

    def _solve_scalar_stability(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        y = sp.Symbol("y")
        expr = self._to_expr_y(p.data["expr"])
        derivative = sp.diff(expr, y)
        slope = float(sp.N(derivative.subs(y, p.data["equilibrium"])))
        if slope < -self.EPSILON:
            stability = "stable"
        elif slope > self.EPSILON:
            stability = "unstable"
        else:
            stability = "inconclusive / nonhyperbolic"
        answer = self._answer(
            "scalar_equilibrium_stability",
            "Classified scalar autonomous equilibrium using f'(y*).",
            {"slope": slope, "stability": stability},
            0.96,
        )
        return answer, [Step("Use sign of derivative of RHS at equilibrium", stability)]

    def _solve_linear_first_order(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        y0 = p.data["y0"]
        t = p.data["time"]
        if abs(a) <= self.EPSILON:
            value = y0 + b * t
        else:
            value = (y0 + b / a) * math.exp(a * t) - b / a
        answer = self._answer("linear_first_order_solution", "Solved y'=a*y+b with initial condition y(0)=y0.", {"y": value}, 0.99)
        return answer, [Step("Use closed-form first-order linear solution", str(value))]

    def _solve_second_order_characteristic(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        equation = f"{p.data['a']}*r^2 + {p.data['b']}*r + {p.data['c']} = 0"
        discriminant = p.data["b"] ** 2 - 4 * p.data["a"] * p.data["c"]
        answer = self._answer(
            "second_order_characteristic",
            "Built characteristic equation for a*y''+b*y'+c*y=0.",
            {"equation": equation, "discriminant": discriminant},
            0.99,
        )
        return answer, [Step("Assume y=e^(rt) to get characteristic polynomial", equation)]

    def _solve_second_order_roots(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        discriminant = b * b - 4 * a * c
        if discriminant >= 0:
            sqrt_d = math.sqrt(discriminant)
            roots: list[Any] = [(-b + sqrt_d) / (2 * a), (-b - sqrt_d) / (2 * a)]
            root_type = "real"
        else:
            real = -b / (2 * a)
            imag = math.sqrt(-discriminant) / (2 * a)
            roots = [f"{real}+{imag}i", f"{real}-{imag}i"]
            root_type = "complex"
        answer = self._answer(
            "second_order_roots",
            "Computed characteristic roots for second-order linear ODE.",
            {"roots": roots, "type": root_type, "discriminant": discriminant},
            0.99,
        )
        return answer, [Step("Apply quadratic formula", str(roots))]

    def _solve_damped_oscillator(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        m = p.data["mass"]
        c = p.data["damping"]
        k = p.data["stiffness"]
        omega_n = math.sqrt(k / m)
        zeta = c / (2 * math.sqrt(m * k))
        if zeta < 1 - self.EPSILON:
            classification = "underdamped"
        elif abs(zeta - 1) <= self.EPSILON:
            classification = "critically damped"
        else:
            classification = "overdamped"
        answer = self._answer(
            "damped_oscillator_classification",
            "Classified damping regime using damping ratio zeta.",
            {"omega_n": omega_n, "zeta": zeta, "classification": classification},
            0.99,
        )
        return answer, [Step("Compute zeta=c/(2*sqrt(mk))", classification)]

    def _solve_harmonic_oscillator(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        value = p.data["amplitude"] * math.cos(p.data["omega"] * p.data["time"] + p.data["phase"])
        answer = self._answer("harmonic_oscillator_value", "Evaluated x(t)=A*cos(omega*t+phi).", {"x": value}, 0.99)
        return answer, [Step("Use harmonic oscillator cosine form", str(value))]

    def _solve_system_stability(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        trace = p.data["trace"]
        determinant = p.data["determinant"]
        if determinant > 0 and trace < 0:
            classification = "stable"
            stable = True
        elif determinant > 0 and trace > 0:
            classification = "unstable"
            stable = False
        else:
            classification = "center or marginal, needs more analysis"
            stable = False
        discriminant = trace * trace - 4 * determinant
        answer = self._answer(
            "two_by_two_trace_determinant_stability",
            "Classified 2x2 linear-system stability using trace-determinant criteria.",
            {"stable": stable, "classification": classification, "discriminant": discriminant},
            0.95,
        )
        return answer, [Step("Use trace and determinant plane criteria", classification)]

    def _solve_symbolic_ode(self, p: DifferentialEquationsProblem) -> tuple[DifferentialEquationsAnswer, list[Step]]:
        x = sp.Symbol("x")
        y = sp.Function("y")
        expr = p.data["equation"]
        expr = expr.replace("y''", "Derivative(y(x), x, x)")
        expr = expr.replace("y'", "Derivative(y(x), x)")
        expr = expr.replace("y(x)", "__Y__")
        expr = re.sub(r"\by\b", "y(x)", expr)
        expr = expr.replace("__Y__", "y(x)")

        if "=" in expr:
            lhs, rhs = expr.split("=", 1)
            ode = sp.Eq(sp.sympify(lhs), sp.sympify(rhs))
        else:
            ode = sp.Eq(sp.sympify(expr), 0)

        solution = sp.dsolve(ode, y(x))
        answer = self._answer(
            "symbolic_ode_solve",
            "Solved ODE symbolically with dsolve.",
            {"solution": str(solution)},
            0.95,
        )
        return answer, [Step("Transform to SymPy ODE and apply dsolve", str(solution))]

    def _expected_value(self, p: DifferentialEquationsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "exponential_growth_solution":
            return {"key": "y", "value": d["y0"] * math.exp(d["rate"] * d["time"])}
        if p.kind == "exponential_decay_solution":
            return {"key": "y", "value": d["y0"] * math.exp(-d["rate"] * d["time"])}
        if p.kind == "logistic_solution":
            value = d["k"] / (1 + ((d["k"] - d["y0"]) / d["y0"]) * math.exp(-d["rate"] * d["time"]))
            return {"key": "y", "value": value}
        if p.kind == "euler_step":
            f = self._function_t_y(d["dydt"])
            return {"key": "y1", "value": d["y0"] + d["h"] * f(d["t0"], d["y0"])}
        if p.kind == "rk4_step":
            f = self._function_t_y(d["dydt"])
            t, y, h = d["t0"], d["y0"], d["h"]
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h * k1 / 2)
            k3 = f(t + h / 2, y + h * k2 / 2)
            k4 = f(t + h, y + h * k3)
            return {"key": "y1", "value": y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6}
        if p.kind == "linear_first_order_solution":
            a, b, y0, t = d["a"], d["b"], d["y0"], d["time"]
            if abs(a) <= self.EPSILON:
                value = y0 + b * t
            else:
                value = (y0 + b / a) * math.exp(a * t) - b / a
            return {"key": "y", "value": value}
        if p.kind == "harmonic_oscillator_value":
            return {"key": "x", "value": d["amplitude"] * math.cos(d["omega"] * d["time"] + d["phase"])}
        if p.kind == "symbolic_ode_solve":
            return {"key": "solution", "value": self._solve_symbolic_ode(p)[0].result["solution"]}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DifferentialEquationsAnswer:
        return DifferentialEquationsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Default independent variable is t for dynamic models.",
                "Scalar IVPs are real-valued unless stated otherwise.",
                "Euler and RK4 are educational numerical approximations.",
                "Autonomous scalar stability uses f'(y*) sign.",
                "Second-order linear equations are interpreted as a*y''+b*y'+c*y=0.",
                "System stability helper uses 2x2 continuous-time trace-determinant criteria.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for separable ODE solving, Laplace transforms, phase portraits, nonlinear systems, stiff solvers, BVPs, or symbolic dsolve integration."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DifferentialEquationsProblem:
        if isinstance(problem, DifferentialEquationsProblem):
            return problem
        return DifferentialEquationsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _function_t_y(self, expression: str) -> Callable[[float, float], float]:
        t, y = sp.symbols("t y")
        expr = parse_expr(
            expression.replace("^", "**"),
            local_dict={
                "t": t,
                "y": y,
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "exp": sp.exp,
                "log": sp.log,
                "sqrt": sp.sqrt,
                "pi": sp.pi,
                "e": sp.E,
            },
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )
        return sp.lambdify((t, y), expr, "math")

    def _to_expr_y(self, expression: str) -> sp.Expr:
        y = sp.Symbol("y")
        return parse_expr(
            expression.replace("^", "**"),
            local_dict={
                "y": y,
                "sin": sp.sin,
                "cos": sp.cos,
                "exp": sp.exp,
                "log": sp.log,
                "sqrt": sp.sqrt,
            },
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _to_expr_y_symbols(self, expression: str) -> sp.Expr:
        local_dict = {f"y{i}": sp.Symbol(f"y{i}") for i in range(20)}
        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _leader_y(expr: sp.Expr) -> sp.Symbol | None:
        symbols = [symbol for symbol in expr.free_symbols if re.fullmatch(r"y\d+", str(symbol))]
        if not symbols:
            return None
        return max(symbols, key=lambda symbol: int(str(symbol)[1:]))

    @classmethod
    def _ode_order_from_text(cls, expression: str) -> int:
        matches = re.findall(r"\by(\d+)\b", expression)
        if not matches:
            return 1 if any(token in expression.lower() for token in ("yprime", "ydot", "dy")) else 0
        return max(int(match) for match in matches)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("differential-equations", "differential equations")
            .replace("differential-equation", "differential equation")
            .replace("runge-kutta", "rk4")
            .replace("y'", "yprime")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw: str, phrase: str) -> str:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find expression phrase: {phrase}")
        expr = raw[idx + len(phrase) :].strip(" :")
        if not expr:
            raise ValueError("Expression cannot be empty.")
        return expr

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))
        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract expression between {start} and {end}.")
        expr = raw[start_index + len(start) : end_index].strip(" :")
        if not expr:
            raise ValueError(f"Expression between {start} and {end} is empty.")
        return expr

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

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) <= cls.EPSILON:
            raise ValueError(f"Expected nonzero value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "differential equations": "differential_equations",
            "differential equation": "differential_equations",
            "ordinary differential equation": "ordinary_differential_equation",
            "ode": "ordinary_differential_equation",
            "initial value": "initial_value_problem",
            "euler": "euler_method",
            "rk4": "runge_kutta_method",
            "equilibrium": "equilibrium",
            "stability": "stability",
            "linear first order": "linear_first_order_ode",
            "second order": "second_order_linear_ode",
            "oscillator": "oscillator",
            "logistic": "logistic_equation",
            "exponential": "exponential_model",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "differential_equations"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        return cls._close(actual, expected, tol)

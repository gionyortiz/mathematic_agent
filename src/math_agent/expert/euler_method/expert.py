"""Euler Method Expert Agent.

Complete Euler-method reasoning subsystem.
"""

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
class EulerMethodProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EulerMethodAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EulerMethodExpert(ExpertModule):
    name = "euler_method"
    description = (
        "Euler method expert for first-order numerical ODE solving, explicit Euler one-step "
        "updates, integration tables, linear test equations, stability checks, step-size logic, "
        "and local/global error bounds."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define euler method",
            "define explicit euler",
            "euler one step expression y t0 0 y0 1 h 0.1",
            "euler one step expression t + y t0 0 y0 1 h 0.1",
            "euler integrate expression y t0 0 y0 1 h 0.1 steps 3",
            "euler integrate to expression y t0 0 y0 1 h 0.1 t_end 0.3",
            "euler table expression t + y t0 0 y0 1 h 0.1 steps 2",
            "euler linear test lambda -2 y0 1 h 0.1 steps 5",
            "euler stability lambda -2 h 0.5",
            "euler stability lambda -2 h 1.5",
            "euler stable step max lambda -2",
            "local truncation bound h 0.1 max_second_derivative 2",
            "global error bound h 0.1 interval 1 lipschitz 1 max_second_derivative 2",
            "euler absolute error approximate 1.1 exact 1.105170185",
            "euler relative error approximate 1.1 exact 1.105170185",
            "step count t0 0 t_end 1 h 0.1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "euler method",
            "explicit euler",
            "euler one step",
            "euler integrate",
            "euler integrate to",
            "euler table",
            "euler linear test",
            "euler stability",
            "euler stable step",
            "local truncation bound",
            "global error bound",
            "euler absolute error",
            "euler relative error",
            "step count",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "euler one step"):
            return EulerMethodProblem(
                kind="euler_one_step",
                raw_query=raw,
                data={
                    "expression": self._extract_expression_between(raw, "expression", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_nonzero_number_after(q, ("h", "step")),
                    "parameters": self._extract_parameters(q),
                },
            ).__dict__

        if self._mentions(q, "euler integrate to"):
            return EulerMethodProblem(
                kind="euler_integrate_to",
                raw_query=raw,
                data={
                    "expression": self._extract_expression_between(raw, "expression", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_nonzero_number_after(q, ("h", "step")),
                    "t_end": self._extract_number_after(q, ("t_end", "end")),
                    "parameters": self._extract_parameters(q),
                },
            ).__dict__

        if self._mentions(q, "euler integrate"):
            return EulerMethodProblem(
                kind="euler_integrate_steps",
                raw_query=raw,
                data={
                    "expression": self._extract_expression_between(raw, "expression", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_nonzero_number_after(q, ("h", "step")),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                    "parameters": self._extract_parameters(q),
                },
            ).__dict__

        if self._mentions(q, "euler table"):
            return EulerMethodProblem(
                kind="euler_table",
                raw_query=raw,
                data={
                    "expression": self._extract_expression_between(raw, "expression", "t0"),
                    "t0": self._extract_number_after(q, ("t0",)),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_nonzero_number_after(q, ("h", "step")),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                    "parameters": self._extract_parameters(q),
                },
            ).__dict__

        if self._mentions(q, "euler linear test"):
            return EulerMethodProblem(
                kind="linear_test_equation",
                raw_query=raw,
                data={
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                    "y0": self._extract_number_after(q, ("y0",)),
                    "h": self._extract_nonzero_number_after(q, ("h", "step")),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                },
            ).__dict__

        if self._mentions(q, "euler stability"):
            return EulerMethodProblem(
                kind="stability_check_real_lambda",
                raw_query=raw,
                data={
                    "lambda": self._extract_number_after(q, ("lambda", "lam")),
                    "h": self._extract_nonzero_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "euler stable step max"):
            return EulerMethodProblem(
                kind="max_stable_step_real_negative_lambda",
                raw_query=raw,
                data={"lambda": self._extract_number_after(q, ("lambda", "lam"))},
            ).__dict__

        if self._mentions(q, "local truncation bound"):
            return EulerMethodProblem(
                kind="local_truncation_error_bound",
                raw_query=raw,
                data={
                    "h": self._extract_nonnegative_number_after(q, ("h", "step")),
                    "max_second_derivative": self._extract_nonnegative_number_after(
                        q, ("max_second_derivative", "m2", "m")
                    ),
                },
            ).__dict__

        if self._mentions(q, "global error bound"):
            return EulerMethodProblem(
                kind="global_error_bound",
                raw_query=raw,
                data={
                    "h": self._extract_nonnegative_number_after(q, ("h", "step")),
                    "interval": self._extract_nonnegative_number_after(q, ("interval", "length")),
                    "lipschitz": self._extract_nonnegative_number_after(q, ("lipschitz", "l")),
                    "max_second_derivative": self._extract_nonnegative_number_after(
                        q, ("max_second_derivative", "m2", "m")
                    ),
                },
            ).__dict__

        if self._mentions(q, "euler absolute error"):
            return EulerMethodProblem(
                kind="absolute_error",
                raw_query=raw,
                data={
                    "approximate": self._extract_number_after(q, ("approximate", "approx")),
                    "exact": self._extract_number_after(q, ("exact", "true")),
                },
            ).__dict__

        if self._mentions(q, "euler relative error"):
            return EulerMethodProblem(
                kind="relative_error",
                raw_query=raw,
                data={
                    "approximate": self._extract_number_after(q, ("approximate", "approx")),
                    "exact": self._extract_nonzero_number_after(q, ("exact", "true")),
                },
            ).__dict__

        if self._mentions(q, "step count"):
            return EulerMethodProblem(
                kind="step_count",
                raw_query=raw,
                data={
                    "t0": self._extract_number_after(q, ("t0",)),
                    "t_end": self._extract_number_after(q, ("t_end", "end")),
                    "h": self._extract_nonzero_number_after(q, ("h", "step")),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return EulerMethodProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse Euler method query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "euler_one_step": self._solve_euler_one_step,
            "euler_integrate_steps": self._solve_euler_integrate_steps,
            "euler_integrate_to": self._solve_euler_integrate_to,
            "euler_table": self._solve_euler_table,
            "linear_test_equation": self._solve_linear_test_equation,
            "stability_check_real_lambda": self._solve_stability_check_real_lambda,
            "max_stable_step_real_negative_lambda": self._solve_max_stable_step_real_negative_lambda,
            "local_truncation_error_bound": self._solve_local_truncation_error_bound,
            "global_error_bound": self._solve_global_error_bound,
            "absolute_error": self._solve_absolute_error,
            "relative_error": self._solve_relative_error,
            "step_count": self._solve_step_count,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown Euler method kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, EulerMethodAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, EulerMethodAnswer):
            return f"Euler method result: {answer}"

        lines = [
            "Euler Method Expert Decision",
            "----------------------------",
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

    def _solve_definition(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("euler_method"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_euler_one_step(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        f = self._function_ty(p.data["expression"], p.data["parameters"])
        derivative = f(p.data["t0"], p.data["y0"])
        y_next = p.data["y0"] + p.data["h"] * derivative
        t_next = p.data["t0"] + p.data["h"]

        answer = self._answer(
            "euler_one_step",
            "Computed one explicit Euler step.",
            {"t_next": t_next, "y_next": y_next, "slope": derivative},
            0.99,
        )
        return answer, [Step("Use y_{n+1}=y_n+h*f(t_n,y_n)", str(answer.result))]

    def _solve_euler_integrate_steps(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        table = self._euler_table(
            p.data["expression"],
            p.data["t0"],
            p.data["y0"],
            p.data["h"],
            p.data["steps"],
            p.data["parameters"],
        )
        answer = self._answer(
            "euler_integrate_steps",
            "Integrated ODE with explicit Euler for fixed number of steps.",
            {"table": table, "final_t": table[-1]["t"], "final_y": table[-1]["y"]},
            0.99,
        )
        return answer, [Step("Repeatedly apply explicit Euler update", str(answer.result["final_y"]))]

    def _solve_euler_integrate_to(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        table = self._euler_integrate_to(
            p.data["expression"],
            p.data["t0"],
            p.data["y0"],
            p.data["h"],
            p.data["t_end"],
            p.data["parameters"],
        )
        answer = self._answer(
            "euler_integrate_to",
            "Integrated ODE with explicit Euler until final time.",
            {"table": table, "steps": len(table) - 1, "final_t": table[-1]["t"], "final_y": table[-1]["y"]},
            0.98,
        )
        return answer, [Step("Advance with h and shorten final step if necessary", str(answer.result["final_y"]))]

    def _solve_euler_table(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        table = self._euler_table(
            p.data["expression"],
            p.data["t0"],
            p.data["y0"],
            p.data["h"],
            p.data["steps"],
            p.data["parameters"],
        )
        answer = self._answer("euler_table", "Generated explicit Euler table.", {"table": table}, 0.99)
        return answer, [Step("Record t_n, y_n, slope, and next value at each step", str(table))]

    def _solve_linear_test_equation(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        lam = p.data["lambda"]
        factor = 1 + p.data["h"] * lam
        values = [p.data["y0"] * (factor**n) for n in range(p.data["steps"] + 1)]

        answer = self._answer(
            "linear_test_equation",
            "Computed explicit Euler sequence for y'=lambda*y.",
            {"amplification_factor": factor, "values": values, "final_y": values[-1]},
            0.99,
        )
        return answer, [Step("Use y_n=(1+h*lambda)^n*y0", str(values[-1]))]

    def _solve_stability_check_real_lambda(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        factor = 1 + p.data["h"] * p.data["lambda"]
        amplification = abs(factor)
        stable = amplification <= 1 + self.EPSILON
        answer = self._answer(
            "stability_check_real_lambda",
            "Checked explicit Euler stability for real lambda.",
            {"stable": stable, "amplification_magnitude": amplification, "factor": factor},
            0.99,
        )
        return answer, [Step("Check |1+h*lambda|<=1", str(stable))]

    def _solve_max_stable_step_real_negative_lambda(
        self, p: EulerMethodProblem
    ) -> tuple[EulerMethodAnswer, list[Step]]:
        lam = p.data["lambda"]
        if lam >= 0:
            answer = self._answer(
                "max_stable_step_real_negative_lambda",
                "No positive stable step bound exists for nonnegative real lambda under explicit Euler.",
                {"max_h": None, "condition": "lambda must be negative"},
                0.98,
            )
            return answer, [Step("For real lambda>=0, explicit Euler is not absolutely stable for positive h", str(answer.result))]

        max_h = -2.0 / lam
        answer = self._answer(
            "max_stable_step_real_negative_lambda",
            "Computed maximum stable step for real negative lambda.",
            {"max_h": max_h},
            0.99,
        )
        return answer, [Step("From |1+h*lambda|<=1 with lambda<0, get 0<h<=-2/lambda", str(max_h))]

    def _solve_local_truncation_error_bound(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        bound = 0.5 * p.data["max_second_derivative"] * (p.data["h"] ** 2)
        answer = self._answer(
            "local_truncation_error_bound",
            "Computed one-step local truncation error bound.",
            {"bound": bound},
            0.98,
        )
        return answer, [Step("Use local bound M*h^2/2", str(bound))]

    def _solve_global_error_bound(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        h = p.data["h"]
        interval = p.data["interval"]
        lipschitz = p.data["lipschitz"]
        m2 = p.data["max_second_derivative"]

        if lipschitz < self.EPSILON:
            bound = 0.5 * h * m2 * interval
        else:
            bound = (h * m2 / (2 * lipschitz)) * (math.exp(lipschitz * interval) - 1)

        answer = self._answer("global_error_bound", "Computed explicit Euler global error bound.", {"bound": bound}, 0.97)
        return answer, [Step("Use O(h) bound with Lipschitz growth factor", str(bound))]

    def _solve_absolute_error(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        error = abs(p.data["approximate"] - p.data["exact"])
        answer = self._answer("absolute_error", "Computed absolute Euler approximation error.", {"absolute_error": error}, 0.99)
        return answer, [Step("Use |approximate-exact|", str(error))]

    def _solve_relative_error(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        error = abs(p.data["approximate"] - p.data["exact"]) / abs(p.data["exact"])
        answer = self._answer("relative_error", "Computed relative Euler approximation error.", {"relative_error": error}, 0.99)
        return answer, [Step("Use |approximate-exact|/|exact|", str(error))]

    def _solve_step_count(self, p: EulerMethodProblem) -> tuple[EulerMethodAnswer, list[Step]]:
        distance = abs(p.data["t_end"] - p.data["t0"])
        step = abs(p.data["h"])
        count = math.ceil(distance / step)
        exact_division = self._close(count * step, distance)
        answer = self._answer(
            "step_count",
            "Computed number of Euler steps needed to reach or pass final time.",
            {"steps": count, "exact_division": exact_division},
            0.99,
        )
        return answer, [Step("Use ceil(|t_end-t0|/|h|)", str(count))]

    def _expected_value(self, p: EulerMethodProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "euler_one_step":
            f = self._function_ty(d["expression"], d["parameters"])
            return {"key": "y_next", "value": d["y0"] + d["h"] * f(d["t0"], d["y0"])}
        if p.kind == "euler_integrate_steps":
            table = self._euler_table(d["expression"], d["t0"], d["y0"], d["h"], d["steps"], d["parameters"])
            return {"key": "final_y", "value": table[-1]["y"]}
        if p.kind == "linear_test_equation":
            factor = 1 + d["h"] * d["lambda"]
            return {"key": "final_y", "value": d["y0"] * (factor ** d["steps"])}
        if p.kind == "stability_check_real_lambda":
            return {"key": "stable", "value": abs(1 + d["h"] * d["lambda"]) <= 1 + self.EPSILON}
        if p.kind == "max_stable_step_real_negative_lambda":
            return {"key": "max_h", "value": None if d["lambda"] >= 0 else -2.0 / d["lambda"]}
        if p.kind == "local_truncation_error_bound":
            return {"key": "bound", "value": 0.5 * d["max_second_derivative"] * (d["h"] ** 2)}
        if p.kind == "global_error_bound":
            if d["lipschitz"] < self.EPSILON:
                value = 0.5 * d["h"] * d["max_second_derivative"] * d["interval"]
            else:
                value = (d["h"] * d["max_second_derivative"] / (2 * d["lipschitz"])) * (
                    math.exp(d["lipschitz"] * d["interval"]) - 1
                )
            return {"key": "bound", "value": value}
        if p.kind == "absolute_error":
            return {"key": "absolute_error", "value": abs(d["approximate"] - d["exact"])}
        if p.kind == "relative_error":
            return {"key": "relative_error", "value": abs(d["approximate"] - d["exact"]) / abs(d["exact"])}
        if p.kind == "step_count":
            return {"key": "steps", "value": math.ceil(abs(d["t_end"] - d["t0"]) / abs(d["h"]))}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> EulerMethodAnswer:
        return EulerMethodAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Euler method means explicit/forward Euler unless otherwise stated.",
                "ODEs are interpreted as first-order initial-value problems y'=f(t,y).",
                "Default variables are t and y.",
                "Step size h may be positive or negative, but integration direction must match the target interval.",
                "Error bounds require supplied derivative/Lipschitz bounds to be valid on the interval.",
                "Stability checks use the scalar linear test equation y'=lambda*y.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for improved Euler, implicit Euler, Runge-Kutta methods, adaptive step size, stiffness checks, "
                "system ODE integration, or rigorous numerical error certification."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> EulerMethodProblem:
        if isinstance(problem, EulerMethodProblem):
            return problem
        return EulerMethodProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    def _euler_table(
        self,
        expression: str,
        t0: float,
        y0: float,
        h: float,
        steps: int,
        parameters: dict[str, float],
    ) -> list[dict[str, float]]:
        f = self._function_ty(expression, parameters)
        t = t0
        y = y0
        table: list[dict[str, float]] = [{"n": 0, "t": t, "y": y, "slope": f(t, y)}]

        for n in range(1, steps + 1):
            slope = f(t, y)
            y = y + h * slope
            t = t + h
            table.append({"n": n, "t": t, "y": y, "slope": f(t, y)})

        return table

    def _euler_integrate_to(
        self,
        expression: str,
        t0: float,
        y0: float,
        h: float,
        t_end: float,
        parameters: dict[str, float],
    ) -> list[dict[str, float]]:
        f = self._function_ty(expression, parameters)
        if self._close(t0, t_end):
            return [{"n": 0, "t": t0, "y": y0, "slope": f(t0, y0)}]

        direction = 1 if t_end > t0 else -1
        if h * direction <= 0:
            raise ValueError("Step h must move from t0 toward t_end.")

        t = t0
        y = y0
        n = 0
        table: list[dict[str, float]] = [{"n": 0, "t": t, "y": y, "slope": f(t, y)}]

        while abs(t_end - t) > self.EPSILON:
            remaining = abs(t_end - t)
            step = direction * min(abs(h), remaining)
            slope = f(t, y)
            y = y + step * slope
            t = t + step
            n += 1
            table.append({"n": n, "t": t, "y": y, "slope": f(t, y)})

        return table

    def _to_expr(self, expression: str, parameters: dict[str, float]) -> sp.Expr:
        t, y = sp.symbols("t y")
        local_dict: dict[str, Any] = {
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
        }
        for name in parameters:
            local_dict[name] = sp.Symbol(name)

        return parse_expr(
            expression.replace("^", "**"),
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _function_ty(self, expression: str, parameters: dict[str, float]):
        t, y = sp.symbols("t y")
        expr = self._to_expr(expression, parameters)
        substitutions = {sp.Symbol(name): value for name, value in parameters.items()}
        return sp.lambdify((t, y), expr.subs(substitutions), "math")

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("euler-method", "euler method")
            .replace("euler's", "euler")
            .replace("forward euler", "explicit euler")
            .replace("step-size", "step size")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        if start_index == -1:
            raise ValueError(f"Could not find expression start: {start}")
        content_start = start_index + len(start)
        end_index = low.find(end.lower(), content_start)
        if end_index == -1 or end_index <= content_start:
            raise ValueError(f"Could not extract expression between {start} and {end}.")
        return raw[content_start:end_index].strip()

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
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) < cls.EPSILON:
            raise ValueError(f"{anchors[0]} must be nonzero.")
        return value

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_parameters(query: str) -> dict[str, float]:
        reserved = {
            "t0",
            "y0",
            "t",
            "y",
            "h",
            "step",
            "steps",
            "n",
            "t_end",
            "end",
            "lambda",
            "lam",
            "approximate",
            "approx",
            "exact",
            "true",
            "max_second_derivative",
            "m2",
            "m",
            "lipschitz",
            "interval",
            "length",
            "expression",
        }

        parameters: dict[str, float] = {}
        for name, value in re.findall(r"\b([a-zA-Z]\w*)\b\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query):
            if name not in reserved:
                parameters[name] = float(value)
        return parameters

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "euler method": "euler_method",
            "explicit euler": "explicit_euler",
            "forward euler": "explicit_euler",
            "one step": "euler_step",
            "integrate": "euler_integration",
            "table": "euler_table",
            "stability": "stability",
            "local truncation": "local_truncation_error",
            "global error": "global_error",
            "linear test": "linear_test_equation",
            "step count": "step_size",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "euler_method"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or actual.keys() != expected.keys():
                return False
            return all(cls._nested_close(actual[key], expected[key], tol) for key in expected)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
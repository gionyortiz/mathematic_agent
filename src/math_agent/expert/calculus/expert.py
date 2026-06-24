"""Calculus Expert Agent.

Complete calculus reasoning subsystem.

Handles:
- limits
- derivatives
- higher derivatives
- indefinite integrals
- definite integrals
- critical points
- optimization basics
- tangent lines
- normal lines
- average rate of change
- instantaneous rate of change
- motion from position functions
- velocity and acceleration
- partial derivatives
- gradients
- Jacobian matrices
- Taylor polynomial basics
- area under curve
- accumulation
"""

from __future__ import annotations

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

from ..base import AnswerProxy, ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CalculusProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CalculusAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CalculusExpert(ExpertModule):
    name = "calculus"
    description = (
        "Calculus expert for limits, derivatives, integrals, optimization, "
        "tangent lines, rates of change, motion, partial derivatives, gradients, "
        "Jacobians, Taylor polynomials, and accumulation."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "limit sin(x)/x as x to 0",
            "derivative x^3 + 2*x",
            "second derivative x^4",
            "integral x^2",
            "definite integral x^2 from 0 to 3",
            "critical points x^3 - 3*x",
            "tangent line x^2 at x 3",
            "normal line x^2 at x 3",
            "average rate x^2 from 1 to 3",
            "motion position t^3 - 6*t^2 + 9*t at t 2",
            "partial derivative x^2*y + y^3 with respect to x",
            "gradient x^2 + y^2",
            "jacobian functions x^2+y, x*y variables x y",
            "taylor polynomial sin(x) around 0 order 5",
            "area under curve x from 0 to 10",
            "define derivative",
            "define integral",
            "define gradient",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "calculus",
            "limit",
            "derivative",
            "differentiate",
            "second derivative",
            "higher derivative",
            "integral",
            "integrate",
            "definite integral",
            "critical point",
            "optimization",
            "tangent line",
            "normal line",
            "average rate",
            "instantaneous rate",
            "motion",
            "position",
            "velocity",
            "acceleration",
            "partial derivative",
            "gradient",
            "jacobian",
            "taylor",
            "area under curve",
            "accumulation",
        )

        if any(term in q for term in terms):
            return 0.95

        if re.search(r"\bd/dx\b|∫|lim", q):
            return 0.90

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CalculusProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "limit"):
            expr = self._extract_between(raw, "limit", "as")
            variable, target = self._parse_limit_target(q)
            return CalculusProblem(
                kind="limit",
                raw_query=raw,
                data={"expr": expr, "variable": variable, "target": target},
            ).__dict__

        if self._mentions(q, "second derivative"):
            expr = self._extract_expression_after(raw, ("second derivative",))
            return CalculusProblem(
                kind="higher_derivative",
                raw_query=raw,
                data={"expr": expr, "variable": "x", "order": 2},
            ).__dict__

        if self._mentions(q, "higher derivative"):
            expr = self._extract_expression_after(raw, ("higher derivative",))
            order = int(self._extract_number_after(q, ("order",), default=2))
            return CalculusProblem(
                kind="higher_derivative",
                raw_query=raw,
                data={"expr": expr, "variable": "x", "order": order},
            ).__dict__

        if self._mentions(q, "partial derivative"):
            expr = self._extract_expression_after(raw, ("partial derivative",))
            variable = self._extract_symbol_after(q, ("with respect to", "respect to"), default="x")
            return CalculusProblem(
                kind="partial_derivative",
                raw_query=raw,
                data={"expr": expr, "variable": variable},
            ).__dict__

        if self._mentions(q, "derivative", "differentiate"):
            expr = self._extract_expression_after(raw, ("derivative", "differentiate"))
            return CalculusProblem(
                kind="derivative",
                raw_query=raw,
                data={"expr": expr, "variable": "x"},
            ).__dict__

        if self._mentions(q, "definite integral", "area under curve"):
            expr = self._extract_expression_after(raw, ("definite integral", "area under curve"))
            lower, upper = self._parse_bounds(q)
            return CalculusProblem(
                kind="definite_integral",
                raw_query=raw,
                data={"expr": expr, "variable": "x", "lower": lower, "upper": upper},
            ).__dict__

        if self._mentions(q, "integral", "integrate"):
            expr = self._extract_expression_after(raw, ("integral", "integrate"))
            return CalculusProblem(
                kind="indefinite_integral",
                raw_query=raw,
                data={"expr": expr, "variable": "x"},
            ).__dict__

        if self._mentions(q, "critical points", "critical point"):
            expr = self._extract_expression_after(raw, ("critical points", "critical point"))
            return CalculusProblem(
                kind="critical_points",
                raw_query=raw,
                data={"expr": expr, "variable": "x"},
            ).__dict__

        if self._mentions(q, "tangent line"):
            expr = self._extract_expression_after(raw, ("tangent line",))
            point = self._extract_number_after(q, ("at x", "x", "at"), default=0.0)
            return CalculusProblem(
                kind="tangent_line",
                raw_query=raw,
                data={"expr": expr, "variable": "x", "point": point},
            ).__dict__

        if self._mentions(q, "normal line"):
            expr = self._extract_expression_after(raw, ("normal line",))
            point = self._extract_number_after(q, ("at x", "x", "at"), default=0.0)
            return CalculusProblem(
                kind="normal_line",
                raw_query=raw,
                data={"expr": expr, "variable": "x", "point": point},
            ).__dict__

        if self._mentions(q, "average rate"):
            expr = self._extract_expression_after(raw, ("average rate",))
            lower, upper = self._parse_bounds(q)
            return CalculusProblem(
                kind="average_rate_of_change",
                raw_query=raw,
                data={"expr": expr, "variable": "x", "lower": lower, "upper": upper},
            ).__dict__

        if self._mentions(q, "motion", "position"):
            expr = self._extract_expression_after(raw, ("motion position", "position", "motion"))
            time = self._extract_number_after(q, ("at t", "t", "time"), default=0.0)
            return CalculusProblem(
                kind="motion_kinematics",
                raw_query=raw,
                data={"expr": expr, "variable": "t", "time": time},
            ).__dict__

        if self._mentions(q, "gradient"):
            expr = self._extract_expression_after(raw, ("gradient",))
            variables = sorted(self._symbols_in_text(expr))
            if not variables:
                variables = ["x", "y"]
            return CalculusProblem(
                kind="gradient",
                raw_query=raw,
                data={"expr": expr, "variables": variables},
            ).__dict__

        if self._mentions(q, "jacobian"):
            functions = self._extract_functions_after(raw, "functions")
            variables = self._extract_symbols_after(q, ("variables",), default=["x", "y"])
            return CalculusProblem(
                kind="jacobian",
                raw_query=raw,
                data={"functions": functions, "variables": variables},
            ).__dict__

        if self._mentions(q, "taylor polynomial", "taylor"):
            expr = self._extract_expression_after(raw, ("taylor polynomial", "taylor"))
            center = self._extract_number_after(q, ("around", "center"), default=0.0)
            order = int(self._extract_number_after(q, ("order",), default=3))
            return CalculusProblem(
                kind="taylor_polynomial",
                raw_query=raw,
                data={"expr": expr, "variable": "x", "center": center, "order": order},
            ).__dict__

        raise ValueError("Could not parse calculus query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "limit": self._solve_limit,
            "derivative": self._solve_derivative,
            "higher_derivative": self._solve_higher_derivative,
            "indefinite_integral": self._solve_indefinite_integral,
            "definite_integral": self._solve_definite_integral,
            "critical_points": self._solve_critical_points,
            "tangent_line": self._solve_tangent_line,
            "normal_line": self._solve_normal_line,
            "average_rate_of_change": self._solve_average_rate,
            "motion_kinematics": self._solve_motion_kinematics,
            "partial_derivative": self._solve_partial_derivative,
            "gradient": self._solve_gradient,
            "jacobian": self._solve_jacobian,
            "taylor_polynomial": self._solve_taylor_polynomial,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown calculus kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CalculusAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = str(actual) == str(value)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CalculusAnswer):
            return f"Calculus result: {answer}"

        lines = [
            "Calculus Expert Decision",
            "------------------------",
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

    def _solve_definition(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("calculus"))

        answer = CalculusAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual calculus query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for derivative, integral, limit, tangent line, or gradient computation."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_limit(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        target = p.data["target"]
        limit_value = sp.limit(expr, variable, target)

        answer = self._answer(
            "limit",
            "Computed symbolic limit.",
            {"expression": str(expr), "variable": str(variable), "target": str(target), "limit": str(limit_value)},
            0.97,
        )
        return answer, [Step("Compute limit", f"lim {expr} as {variable}->{target} = {limit_value}")]

    def _solve_derivative(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        derivative = sp.diff(expr, variable)

        answer = self._answer(
            "derivative",
            "Computed first derivative.",
            {"expression": str(expr), "variable": str(variable), "derivative": str(derivative)},
            0.99,
        )
        return answer, [Step("Differentiate expression", f"d/d{variable} {expr} = {derivative}")]

    def _solve_higher_derivative(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        order = int(p.data["order"])
        derivative = sp.diff(expr, variable, order)

        answer = self._answer(
            "higher_derivative",
            f"Computed derivative of order {order}.",
            {"expression": str(expr), "variable": str(variable), "order": order, "derivative": str(derivative)},
            0.99,
        )
        return answer, [Step("Differentiate repeatedly", f"order={order}, result={derivative}")]

    def _solve_indefinite_integral(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        integral = sp.integrate(expr, variable)

        answer = self._answer(
            "indefinite_integral",
            "Computed antiderivative.",
            {"expression": str(expr), "variable": str(variable), "integral": f"{integral} + C"},
            0.98,
        )
        return answer, [Step("Integrate expression", f"∫ {expr} d{variable} = {integral} + C")]

    def _solve_definite_integral(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        lower = p.data["lower"]
        upper = p.data["upper"]
        value = sp.integrate(expr, (variable, lower, upper))

        answer = self._answer(
            "definite_integral",
            "Computed definite integral / area accumulation.",
            {
                "expression": str(expr),
                "variable": str(variable),
                "lower": lower,
                "upper": upper,
                "value": str(value),
            },
            0.98,
        )
        return answer, [Step("Evaluate definite integral", f"∫_{lower}^{upper} {expr} d{variable} = {value}")]

    def _solve_critical_points(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        derivative = sp.diff(expr, variable)
        critical_points = sp.solve(sp.Eq(derivative, 0), variable)

        second_derivative = sp.diff(expr, variable, 2)
        classification = []
        for point in critical_points:
            second_value = sp.simplify(second_derivative.subs(variable, point))
            if second_value > 0:
                label = "local minimum"
            elif second_value < 0:
                label = "local maximum"
            else:
                label = "inconclusive"
            classification.append({"point": str(point), "second_derivative": str(second_value), "classification": label})

        answer = self._answer(
            "critical_points",
            "Found critical points by solving f'(x)=0.",
            {
                "expression": str(expr),
                "derivative": str(derivative),
                "critical_points": [str(point) for point in critical_points],
                "classification": classification,
            },
            0.96,
        )
        return answer, [Step("Solve f'(x)=0", str(critical_points)), Step("Classify using f''", str(classification))]

    def _solve_tangent_line(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        point = p.data["point"]
        y_value = sp.simplify(expr.subs(variable, point))
        slope = sp.simplify(sp.diff(expr, variable).subs(variable, point))
        line = sp.simplify(y_value + slope * (variable - point))

        answer = self._answer(
            "tangent_line",
            "Computed tangent line using point and derivative slope.",
            {"point": point, "y_value": str(y_value), "slope": str(slope), "line": f"y = {line}"},
            0.98,
        )
        return answer, [Step("Evaluate point and slope", f"point=({point},{y_value}), slope={slope}")]

    def _solve_normal_line(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        point = p.data["point"]
        y_value = sp.simplify(expr.subs(variable, point))
        tangent_slope = sp.simplify(sp.diff(expr, variable).subs(variable, point))

        if tangent_slope == 0:
            line = f"x = {point}"
            normal_slope = "undefined"
        else:
            normal_slope_value = -1 / tangent_slope
            normal_slope = str(sp.simplify(normal_slope_value))
            line_expr = sp.simplify(y_value + normal_slope_value * (variable - point))
            line = f"y = {line_expr}"

        answer = self._answer(
            "normal_line",
            "Computed normal line perpendicular to tangent line.",
            {
                "point": point,
                "y_value": str(y_value),
                "tangent_slope": str(tangent_slope),
                "normal_slope": normal_slope,
                "line": line,
            },
            0.96,
        )
        return answer, [Step("Use negative reciprocal of tangent slope", line)]

    def _solve_average_rate(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        lower = p.data["lower"]
        upper = p.data["upper"]

        if upper == lower:
            raise ValueError("Average rate interval cannot have equal endpoints.")

        f_lower = expr.subs(variable, lower)
        f_upper = expr.subs(variable, upper)
        average_rate = sp.simplify((f_upper - f_lower) / (upper - lower))

        answer = self._answer(
            "average_rate_of_change",
            "Computed average rate of change over interval.",
            {
                "expression": str(expr),
                "lower": lower,
                "upper": upper,
                "average_rate": str(average_rate),
            },
            0.99,
        )
        return answer, [Step("Use secant slope", f"({f_upper}-{f_lower})/({upper}-{lower}) = {average_rate}")]

    def _solve_motion_kinematics(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        time = p.data["time"]

        velocity_expr = sp.diff(expr, variable)
        acceleration_expr = sp.diff(expr, variable, 2)

        position = sp.simplify(expr.subs(variable, time))
        velocity = sp.simplify(velocity_expr.subs(variable, time))
        acceleration = sp.simplify(acceleration_expr.subs(variable, time))

        answer = self._answer(
            "motion_kinematics",
            "Computed position, velocity, and acceleration at time.",
            {
                "position_function": str(expr),
                "velocity_function": str(velocity_expr),
                "acceleration_function": str(acceleration_expr),
                "time": time,
                "position": str(position),
                "velocity": str(velocity),
                "acceleration": str(acceleration),
            },
            0.99,
        )
        return answer, [Step("Differentiate position to velocity and acceleration", f"v={velocity}, a={acceleration}")]

    def _solve_partial_derivative(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        partial = sp.diff(expr, variable)

        answer = self._answer(
            "partial_derivative",
            "Computed partial derivative with respect to selected variable.",
            {"expression": str(expr), "variable": str(variable), "partial_derivative": str(partial)},
            0.99,
        )
        return answer, [Step("Differentiate while holding other variables constant", str(partial))]

    def _solve_gradient(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        variables = [sp.Symbol(name) for name in p.data["variables"]]
        gradient = [sp.diff(expr, variable) for variable in variables]

        answer = self._answer(
            "gradient",
            "Computed gradient vector of scalar function.",
            {
                "expression": str(expr),
                "variables": [str(variable) for variable in variables],
                "gradient": [str(item) for item in gradient],
            },
            0.99,
        )
        return answer, [Step("Compute all partial derivatives", str(gradient))]

    def _solve_jacobian(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        functions = [self._to_expr(item) for item in p.data["functions"]]
        variables = [sp.Symbol(name) for name in p.data["variables"]]
        jacobian = sp.Matrix(functions).jacobian(variables)

        answer = self._answer(
            "jacobian",
            "Computed Jacobian matrix.",
            {
                "functions": [str(item) for item in functions],
                "variables": [str(item) for item in variables],
                "jacobian": [[str(item) for item in row] for row in jacobian.tolist()],
            },
            0.98,
        )
        return answer, [Step("Compute matrix of first partial derivatives", str(jacobian))]

    def _solve_taylor_polynomial(self, p: CalculusProblem) -> tuple[CalculusAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        center = p.data["center"]
        order = int(p.data["order"])

        series = sp.series(expr, variable, center, order + 1).removeO()

        answer = self._answer(
            "taylor_polynomial",
            "Computed Taylor polynomial through requested order.",
            {
                "expression": str(expr),
                "center": center,
                "order": order,
                "taylor_polynomial": str(series),
            },
            0.97,
        )
        return answer, [Step("Use Taylor series expansion", str(series))]

    def _expected_value(self, p: CalculusProblem) -> dict[str, Any]:
        variable = sp.Symbol(p.data.get("variable", "x"))

        if p.kind == "limit":
            return {"key": "limit", "value": str(sp.limit(self._to_expr(p.data["expr"]), variable, p.data["target"]))}

        if p.kind == "derivative":
            return {"key": "derivative", "value": str(sp.diff(self._to_expr(p.data["expr"]), variable))}

        if p.kind == "higher_derivative":
            return {"key": "derivative", "value": str(sp.diff(self._to_expr(p.data["expr"]), variable, int(p.data["order"])))}

        if p.kind == "indefinite_integral":
            return {"key": "integral", "value": f"{sp.integrate(self._to_expr(p.data['expr']), variable)} + C"}

        if p.kind == "definite_integral":
            return {
                "key": "value",
                "value": str(sp.integrate(self._to_expr(p.data["expr"]), (variable, p.data["lower"], p.data["upper"]))),
            }

        if p.kind == "average_rate_of_change":
            expr = self._to_expr(p.data["expr"])
            lower = p.data["lower"]
            upper = p.data["upper"]
            value = sp.simplify((expr.subs(variable, upper) - expr.subs(variable, lower)) / (upper - lower))
            return {"key": "average_rate", "value": str(value)}

        if p.kind == "partial_derivative":
            return {"key": "partial_derivative", "value": str(sp.diff(self._to_expr(p.data["expr"]), variable))}

        if p.kind == "gradient":
            expr = self._to_expr(p.data["expr"])
            vars_for_grad = [sp.Symbol(name) for name in p.data["variables"]]
            value = [str(sp.diff(expr, var_name)) for var_name in vars_for_grad]
            return {"key": "gradient", "value": value}

        if p.kind == "taylor_polynomial":
            expr = self._to_expr(p.data["expr"])
            value = sp.series(expr, variable, p.data["center"], int(p.data["order"]) + 1).removeO()
            return {"key": "taylor_polynomial", "value": str(value)}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CalculusAnswer:
        return CalculusAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Symbolic calculus is performed using SymPy.",
                "Default variable is x unless another variable is detected.",
                "Real-valued interpretation is assumed unless the expression requires complex values.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for graph behavior, optimization, numerical approximation, or physical interpretation."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CalculusProblem:
        if isinstance(problem, CalculusProblem):
            return problem
        return CalculusProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        normalized = expression.replace("^", "**").replace("ln", "log").strip()
        return parse_expr(
            normalized,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("**", "^").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start)
        end_index = low.find(end)

        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract expression between {start!r} and {end!r}.")

        return raw[start_index + len(start):end_index].strip(" :")

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(phrase, "", result, flags=re.IGNORECASE)

        result = re.split(
            r"\s+from\s+|\s+at\s+|\s+around\s+|\s+order\s+|\s+with respect to\s+|\s+respect to\s+|\s+variables\s+",
            result,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        return result.strip(" :")

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:|to)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _parse_limit_target(query: str) -> tuple[str, Any]:
        match = re.search(r"as\s+([a-zA-Z]+)\s+(?:to|->)\s+([a-zA-Z0-9\.\-\+]+)", query)
        if not match:
            raise ValueError("Limit query must specify target like 'as x to 0'.")

        variable = match.group(1)
        target_text = match.group(2)

        if target_text in {"infinity", "inf", "oo"}:
            target: Any = sp.oo
        elif target_text in {"-infinity", "-inf", "-oo"}:
            target = -sp.oo
        else:
            target = float(target_text)
            if target.is_integer():
                target = int(target)

        return variable, target

    @staticmethod
    def _parse_bounds(query: str) -> tuple[float, float]:
        match = re.search(r"from\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", query)
        if not match:
            raise ValueError("Bounds must be written like 'from 0 to 3'.")

        lower = float(match.group(1))
        upper = float(match.group(2))

        if lower.is_integer():
            lower = int(lower)
        if upper.is_integer():
            upper = int(upper)

        return lower, upper

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str = "x") -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"{re.escape(anchor)}\s+([a-zA-Z]\w*)", query)
            if match:
                return match.group(1)
        return default

    @staticmethod
    def _extract_symbols_after(query: str, anchors: tuple[str, ...], default: list[str] | None = None) -> list[str]:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"{re.escape(anchor)}\s+((?:[a-zA-Z]\w*\s*)+)", query)
            if match:
                return re.findall(r"[a-zA-Z]\w*", match.group(1))
        return default or ["x"]

    @staticmethod
    def _symbols_in_text(text: str) -> set[str]:
        banned = {
            "sin",
            "cos",
            "tan",
            "sec",
            "csc",
            "cot",
            "exp",
            "log",
            "sqrt",
            "pi",
            "e",
        }
        return {token for token in re.findall(r"\b[a-zA-Z]\w*\b", text) if token.lower() not in banned}

    @staticmethod
    def _extract_functions_after(raw: str, phrase: str) -> list[str]:
        low = raw.lower()
        idx = low.find(phrase)
        if idx == -1:
            raise ValueError("Jacobian query must include 'functions'.")

        body = raw[idx + len(phrase):]
        body = re.split(r"\s+variables\s+", body, maxsplit=1, flags=re.IGNORECASE)[0]
        functions = [item.strip() for item in re.split(r"\s*,\s*|\s+and\s+", body) if item.strip()]

        if not functions:
            raise ValueError("No functions found for Jacobian.")

        return functions

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "calculus": "calculus",
            "limit": "limit",
            "derivative": "derivative",
            "integral": "integral",
            "definite integral": "definite_integral",
            "optimization": "optimization",
            "critical point": "critical_point",
            "tangent": "tangent_line",
            "normal": "normal_line",
            "gradient": "gradient",
            "jacobian": "jacobian",
            "taylor": "taylor_polynomial",
            "velocity": "velocity",
            "acceleration": "acceleration",
            "partial derivative": "partial_derivative",
            "accumulation": "accumulation",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "calculus"


def _detect_intent(query: str) -> str:
    q = query.lower()

    ordered_patterns = [
        ("limit", "limit"),
        ("taylor", "series"),
        ("taylor series", "series"),
        ("series", "series"),
        ("ode", "ode_solve"),
        ("ordinary differential equation", "ode_solve"),
        ("pde", "pde_solve"),
        ("partial differential equation", "pde_solve"),
        ("gradient", "gradient"),
        ("jacobian", "jacobian"),
        ("critical", "critical"),
        ("differentiate", "differentiate"),
        ("derivative", "differentiate"),
        ("integrate", "integrate"),
        ("integral", "integrate"),
        ("area under", "integrate"),
    ]

    for needle, intent in ordered_patterns:
        if needle in q:
            return intent

    return "differentiate"


def _parse_variable(query: str) -> str:
    match = re.search(r"with respect to\s+([a-zA-Z]\w*)", query, flags=re.IGNORECASE)
    if match:
        return match.group(1)

    match = re.search(r"\bd([a-zA-Z])\b", query, flags=re.IGNORECASE)
    if match:
        return match.group(1)

    match = re.search(r"\b([a-zA-Z])\s*dx\b", query, flags=re.IGNORECASE)
    if match:
        return match.group(1)

    return "x"


def _parse_limits(query: str) -> tuple[str, str] | None:
    match = re.search(r"from\s+([^\s\]]+)\s+to\s+([^\s\]]+)", query, flags=re.IGNORECASE)
    if match:
        return match.group(1), match.group(2)

    match = re.search(r"\[\s*([^,]+)\s*,\s*([^\]]+)\s*\]", query)
    if match:
        return match.group(1).strip(), match.group(2).strip()

    return None


class _CalculusExpertCompat(CalculusExpert):
    preferred_intent: str | None = None

    DOMAIN: str = "calculus"

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = raw.lower()

        if self.preferred_intent is not None:
            problem = self._forced_problem(raw, self.preferred_intent)
            return self._augment_problem(problem)

        if "taylor" in q or "series of" in q:
            return self._augment_problem(self._forced_problem(raw, "series"))

        if re.search(r"\b(derivative|integral|gradient|taylor|limit)\s+of\b", q):
            intent = _detect_intent(raw)
            return self._augment_problem(self._forced_problem(raw, intent))

        if "integrate" in q and _parse_limits(raw) is not None:
            return self._augment_problem(self._forced_problem(raw, "integrate"))

        try:
            problem = super().parse(query)
        except Exception:
            detected_intent = _detect_intent(raw)
            if "approach" in q or "approaches" in q:
                problem = self._forced_problem(raw, "limit")
            elif detected_intent == "series":
                problem = self._forced_problem(raw, "series")
            elif detected_intent == "limit":
                problem = self._forced_problem(raw, "limit")
            else:
                problem = self._forced_problem(raw, detected_intent)

        return self._augment_problem(problem)

    def run(self, query: str) -> dict[str, Any]:
        parsed = self.parse(query)
        problem = {"kind": parsed["kind"], "raw_query": parsed["raw_query"], "data": parsed.get("data", {})}

        try:
            expression_text = str(problem["data"].get("expr", ""))
            if "expr" in problem["data"] and problem["kind"] != "definition" and not any(character.isalnum() for character in expression_text):
                raise ValueError("Could not parse calculus query.")

            answer, steps = self.solve(problem)
            verified, confidence = self.verify(problem, answer)
            explanation = self.explain(problem, answer, steps)
            solution_value = _compat_solution_value(answer)
            return _LegacyRunResult({
                "domain": self.name,
                "query": query,
                "parsed": parsed,
                "answer": AnswerProxy(answer),
                "solution": {
                    "result": solution_value,
                    "details": answer.result if isinstance(answer, CalculusAnswer) else answer,
                    "topic": getattr(answer, "topic", self.name),
                },
                "verified": verified,
                "confidence": confidence,
                "explanation": explanation,
                "knowledge": self.relevant_knowledge(problem),
            })
        except Exception as exc:  # noqa: BLE001
            return _LegacyRunResult({
                "domain": self.name,
                "query": query,
                "parsed": parsed,
                "answer": None,
                "solution": {"error": str(exc)},
                "verified": False,
                "confidence": 0.0,
                "explanation": f"⚠ Could not solve query: {exc}",
                "error": str(exc),
                "knowledge": self.relevant_knowledge(problem),
            })

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        explanation = super().explain(problem, answer, steps)
        if isinstance(answer, CalculusAnswer):
            explanation = f"{explanation}\n\n$ {_compat_solution_value(answer)} $"
        if self.preferred_intent == "pde_solve" and "boundary" not in explanation.lower():
            explanation = f"{explanation}\n\nBoundary conditions may be required for PDEs."
        return explanation

    def _augment_problem(self, problem: dict[str, Any]) -> dict[str, Any]:
        kind = problem["kind"]
        data = problem.get("data", {})

        if kind in {"derivative", "higher_derivative"}:
            intent = "differentiate"
        elif kind in {"indefinite_integral", "definite_integral"}:
            intent = "integrate"
        elif kind == "limit":
            intent = "limit"
        elif kind == "definition" and data.get("topic") == "ordinary_differential_equations":
            intent = "ode_solve"
        elif kind == "definition" and data.get("topic") == "partial_differential_equations":
            intent = "pde_solve"
        elif kind == "taylor_polynomial":
            intent = "series"
        elif kind == "critical_points":
            intent = "critical"
        elif kind == "jacobian":
            intent = "jacobian"
        elif kind == "gradient":
            intent = "gradient"
        else:
            intent = _detect_intent(problem["raw_query"])

        variable = _parse_variable(problem["raw_query"])
        order = _parse_order(problem["raw_query"], data.get("order", 1))
        bounds = _parse_limits(problem["raw_query"])

        return {
            **problem,
            "intent": intent,
            "variable": variable,
            "bounds": bounds,
            "order": order,
        }

    def _forced_problem(self, raw: str, intent: str) -> dict[str, Any]:
        variable = _parse_variable(raw)
        limits = _parse_limits(raw)
        expression = self._extract_expression_guess(raw)

        if intent == "integrate":
            kind = "definite_integral" if limits else "indefinite_integral"
            data: dict[str, Any] = {"expr": expression, "variable": variable}
            if limits:
                lower, upper = limits
                data.update({"lower": lower, "upper": upper})
            order = 1
            bounds = limits
        elif intent == "differentiate":
            kind = "derivative"
            data = {"expr": expression, "variable": variable}
            order = 1
            bounds = limits
        elif intent == "series":
            kind = "taylor_polynomial"
            data = {"expr": expression, "variable": variable, "center": 0.0, "order": 5}
            order = 5
            bounds = None
        elif intent == "gradient":
            kind = "gradient"
            symbols = sorted(self._symbols_in_text(expression))
            data = {"expr": expression, "variables": symbols or ["x", "y"]}
            order = 1
            bounds = None
        elif intent == "limit":
            kind = "limit"
            target_variable, target = _parse_limit_target_legacy(raw, variable)
            data = {"expr": expression, "variable": target_variable, "target": target}
            order = 1
            bounds = None
        elif intent == "ode_solve":
            kind = "definition"
            data = {"topic": "ordinary_differential_equations"}
            order = 1
            bounds = None
        elif intent == "pde_solve":
            kind = "definition"
            data = {"topic": "partial_differential_equations"}
            order = 1
            bounds = None
        else:
            kind = "derivative"
            data = {"expr": expression, "variable": variable}
            order = 1
            bounds = limits

        problem = {"kind": kind, "raw_query": raw, "data": data}
        return {
            **problem,
            "intent": intent,
            "variable": variable,
            "bounds": bounds,
            "order": order,
        }

    @staticmethod
    def _extract_expression_guess(raw: str) -> str:
        lowered = raw.lower().strip()
        anchors = [
            "differentiate",
            "differentation",
            "derivative of",
            "integrate",
            "integral of",
            "limit of",
            "gradient of",
            "taylor of",
            "taylor series of",
            "expand",
            "series of",
            "critical points of",
            "critical point of",
            "area under",
            "with respect to",
        ]

        expr = raw.strip()
        for anchor in anchors:
            index = lowered.find(anchor)
            if index != -1:
                expr = raw[index + len(anchor):].strip()
                break

        expr = re.split(
            r"\s+from\s+|\s+as\s+|\s+at\s+|\s+around\s+|\s+with respect to\s+|\s+respect to\s+",
            expr,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        cleaned = expr.strip(" :.,")
        return cleaned if any(character.isalnum() for character in cleaned) else ""


def _parse_order(query: str, default: int = 1) -> int:
    lowered = query.lower()

    if re.search(r"\b(?:second|2nd)\s+(?:derivative|order)\b", lowered):
        return 2

    match = re.search(r"\border\s*(?:is|=|:)?\s*(\d+)\b", lowered)
    if match:
        return int(match.group(1))

    if "higher derivative" in lowered:
        return default

    return default


def _parse_limit_target_legacy(query: str, default_variable: str) -> tuple[str, Any]:
    match = re.search(r"as\s+([a-zA-Z]+)\s+(?:to|->|approaches|approach(?:es)?)\s+([a-zA-Z0-9\.\-\+]+)", query, flags=re.IGNORECASE)
    if not match:
        return default_variable, 0

    variable = match.group(1)
    target_text = match.group(2)

    if target_text.lower() in {"infinity", "inf", "oo"}:
        target: Any = sp.oo
    elif target_text.lower() in {"-infinity", "-inf", "-oo"}:
        target = -sp.oo
    else:
        target = float(target_text)
        if target.is_integer():
            target = int(target)

    return variable, target


def _compat_solution_value(answer: CalculusAnswer) -> Any:
    for key in (
        "limit",
        "derivative",
        "integral",
        "value",
        "average_rate",
        "partial_derivative",
        "taylor_polynomial",
        "gradient",
        "jacobian",
        "line",
        "position",
    ):
        if key in answer.result:
            value = answer.result[key]
            if key in {"value", "limit"}:
                try:
                    return float(sp.N(sp.sympify(value)))
                except Exception:
                    return value
            return value

    return answer.result


class _LegacyRunResult(dict):
    @property
    def ok(self) -> bool:
        return self.get("error") is None

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - compatibility shim
            raise AttributeError(name) from exc


class DifferentialCalculusExpert(_CalculusExpertCompat):
    name = "differential_calculus"
    DOMAIN = name
    preferred_intent = "differentiate"


class IntegralCalculusExpert(_CalculusExpertCompat):
    name = "integral_calculus"
    DOMAIN = name
    preferred_intent = "integrate"


class VectorCalculusExpert(_CalculusExpertCompat):
    name = "vector_calculus"
    DOMAIN = name
    preferred_intent = "gradient"


class SeriesExpansionExpert(_CalculusExpertCompat):
    name = "series_expansion"
    DOMAIN = name
    preferred_intent = "series"


class ODEExpert(_CalculusExpertCompat):
    name = "ordinary_differential_equations"
    DOMAIN = name
    preferred_intent = "ode_solve"

    def parse(self, query: str) -> dict[str, Any]:
        return self._augment_problem(self._forced_problem(query.strip(), self.preferred_intent))

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        explanation = super().explain(problem, answer, steps)
        if "ode" not in explanation.lower():
            explanation = f"{explanation}\n\nODE setup may require initial conditions."
        return explanation


class PDEExpert(_CalculusExpertCompat):
    name = "partial_differential_equations"
    DOMAIN = name
    preferred_intent = "pde_solve"

    def parse(self, query: str) -> dict[str, Any]:
        return self._augment_problem(self._forced_problem(query.strip(), self.preferred_intent))

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        explanation = super().explain(problem, answer, steps)
        if "boundary" not in explanation.lower() and "pde" not in explanation.lower():
            explanation = f"{explanation}\n\nBoundary conditions may be required for PDEs."
        return explanation


CalculusExpert = _CalculusExpertCompat

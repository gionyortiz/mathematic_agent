"""Convex Analysis Expert Agent.

Complete convex-analysis reasoning subsystem.

Handles:
- convex sets
- convex functions
- affine combinations
- convex combinations
- Jensen inequality
- epigraph checks
- subgradient basics
- gradient optimality
- projection onto intervals
- projection onto boxes
- Euclidean distance to convex set
- support functions
- indicator functions
- conjugate function basics
- strong convexity checks for quadratics
- Lipschitz gradient for quadratics
- convex optimization optimality conditions
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import sympy as sp

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ConvexAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ConvexAnalysisAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ConvexAnalysisExpert(ExpertModule):
    name = "convex_analysis"
    description = (
        "Convex analysis expert for convex sets, convex functions, Jensen inequality, "
        "epigraphs, subgradients, projections, support functions, conjugates, "
        "strong convexity, Lipschitz gradients, and convex optimization conditions."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define convex analysis",
            "define convex set",
            "define convex function",
            "convex combination x 2 y 10 lambda 0.25",
            "is convex combination weights 0.2 0.3 0.5",
            "jensen function x^2 x1 1 x2 3 lambda 0.5",
            "check convex quadratic a 2 b 3 c 1",
            "check strong convex quadratic a 2",
            "quadratic minimizer a 2 b -8 c 1",
            "subgradient absolute value x 0",
            "subgradient absolute value x 3",
            "projection interval value 12 lower 0 upper 10",
            "distance interval value -3 lower 0 upper 10",
            "projection box point 3 -2 lower 0 0 upper 2 2",
            "support interval direction 5 lower 0 upper 10",
            "indicator interval value 5 lower 0 upper 10",
            "indicator interval value 12 lower 0 upper 10",
            "conjugate quadratic coefficient 2 y 8",
            "lipschitz gradient quadratic a 3",
            "optimality gradient norm 0.00001 tolerance 0.001",
            "feasible interval value 5 lower 0 upper 10",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "convex analysis",
            "convex set",
            "convex function",
            "convex combination",
            "jensen",
            "epigraph",
            "subgradient",
            "projection interval",
            "projection box",
            "distance interval",
            "support interval",
            "indicator interval",
            "conjugate",
            "strong convex",
            "lipschitz gradient",
            "quadratic minimizer",
            "check convex quadratic",
            "optimality",
            "feasible interval",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ConvexAnalysisProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "is convex combination"):
            return ConvexAnalysisProblem(
                kind="is_convex_weights",
                raw_query=raw,
                data={"weights": self._extract_vector_after(q, "weights")},
            ).__dict__

        if self._mentions(q, "convex combination"):
            return ConvexAnalysisProblem(
                kind="convex_combination_1d",
                raw_query=raw,
                data={
                    "x": self._extract_number_after(q, ("x",)),
                    "y": self._extract_number_after(q, ("y",)),
                    "lambda": self._extract_probability_after(q, ("lambda", "weight")),
                },
            ).__dict__

        if self._mentions(q, "jensen"):
            return ConvexAnalysisProblem(
                kind="jensen_two_point",
                raw_query=raw,
                data={
                    "function": self._extract_expression_between(raw, "function", "x1"),
                    "x1": self._extract_number_after(q, ("x1",)),
                    "x2": self._extract_number_after(q, ("x2",)),
                    "lambda": self._extract_probability_after(q, ("lambda",)),
                },
            ).__dict__

        if self._mentions(q, "check strong convex quadratic"):
            return ConvexAnalysisProblem(
                kind="quadratic_strong_convexity",
                raw_query=raw,
                data={"a": self._extract_number_after(q, ("a",))},
            ).__dict__

        if self._mentions(q, "check convex quadratic"):
            return ConvexAnalysisProblem(
                kind="quadratic_convexity",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",), default=0.0),
                    "c": self._extract_number_after(q, ("c",), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "quadratic minimizer"):
            return ConvexAnalysisProblem(
                kind="quadratic_minimizer",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "subgradient absolute value"):
            return ConvexAnalysisProblem(
                kind="absolute_value_subgradient",
                raw_query=raw,
                data={"x": self._extract_number_after(q, ("x",))},
            ).__dict__

        if self._mentions(q, "projection interval"):
            return ConvexAnalysisProblem(
                kind="projection_interval",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            ).__dict__

        if self._mentions(q, "distance interval"):
            return ConvexAnalysisProblem(
                kind="distance_interval",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            ).__dict__

        if self._mentions(q, "projection box"):
            return ConvexAnalysisProblem(
                kind="projection_box_2d",
                raw_query=raw,
                data={
                    "point": self._extract_pair_after(q, "point"),
                    "lower": self._extract_pair_after(q, "lower"),
                    "upper": self._extract_pair_after(q, "upper"),
                },
            ).__dict__

        if self._mentions(q, "support interval"):
            return ConvexAnalysisProblem(
                kind="support_function_interval",
                raw_query=raw,
                data={
                    "direction": self._extract_number_after(q, ("direction", "y")),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            ).__dict__

        if self._mentions(q, "indicator interval"):
            return ConvexAnalysisProblem(
                kind="indicator_interval",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            ).__dict__

        if self._mentions(q, "conjugate quadratic"):
            return ConvexAnalysisProblem(
                kind="conjugate_quadratic",
                raw_query=raw,
                data={
                    "coefficient": self._extract_positive_number_after(q, ("coefficient", "a")),
                    "y": self._extract_number_after(q, ("y",)),
                },
            ).__dict__

        if self._mentions(q, "lipschitz gradient quadratic"):
            return ConvexAnalysisProblem(
                kind="quadratic_lipschitz_gradient",
                raw_query=raw,
                data={"a": self._extract_number_after(q, ("a",))},
            ).__dict__

        if self._mentions(q, "optimality gradient norm"):
            return ConvexAnalysisProblem(
                kind="first_order_optimality_check",
                raw_query=raw,
                data={
                    "gradient_norm": self._extract_nonnegative_number_after(q, ("gradient norm", "grad")),
                    "tolerance": self._extract_positive_number_after(q, ("tolerance", "tol")),
                },
            ).__dict__

        if self._mentions(q, "feasible interval"):
            return ConvexAnalysisProblem(
                kind="feasible_interval",
                raw_query=raw,
                data={
                    "value": self._extract_number_after(q, ("value", "x")),
                    "lower": self._extract_number_after(q, ("lower", "a")),
                    "upper": self._extract_number_after(q, ("upper", "b")),
                },
            ).__dict__

        raise ValueError("Could not parse convex analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "convex_combination_1d": self._solve_convex_combination,
            "is_convex_weights": self._solve_is_convex_weights,
            "jensen_two_point": self._solve_jensen_two_point,
            "quadratic_convexity": self._solve_quadratic_convexity,
            "quadratic_strong_convexity": self._solve_quadratic_strong_convexity,
            "quadratic_minimizer": self._solve_quadratic_minimizer,
            "absolute_value_subgradient": self._solve_absolute_value_subgradient,
            "projection_interval": self._solve_projection_interval,
            "distance_interval": self._solve_distance_interval,
            "projection_box_2d": self._solve_projection_box,
            "support_function_interval": self._solve_support_interval,
            "indicator_interval": self._solve_indicator_interval,
            "conjugate_quadratic": self._solve_conjugate_quadratic,
            "quadratic_lipschitz_gradient": self._solve_quadratic_lipschitz_gradient,
            "first_order_optimality_check": self._solve_first_order_optimality,
            "feasible_interval": self._solve_feasible_interval,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown convex analysis kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ConvexAnalysisAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, str):
                ok = actual == value
            elif value == math.inf:
                ok = actual == math.inf
            else:
                ok = self._close(actual, value)

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ConvexAnalysisAnswer):
            return f"Convex analysis result: {answer}"

        lines = [
            "Convex Analysis Expert Decision",
            "-------------------------------",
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

    def _solve_definition(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("convex_analysis"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_convex_combination(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        lam = p.data["lambda"]
        value = lam * p.data["x"] + (1 - lam) * p.data["y"]
        answer = self._answer(
            "convex_combination",
            "Computed lambda*x + (1-lambda)*y for lambda in [0,1].",
            {"value": value},
            0.99,
        )
        return answer, [Step("Apply convex combination formula", str(value))]

    def _solve_is_convex_weights(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        weights = p.data["weights"]
        nonnegative = all(w >= -self.EPSILON for w in weights)
        sum_one = math.isclose(sum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-9)
        valid = nonnegative and sum_one
        answer = self._answer(
            "convex_weights",
            "Checked whether weights define a convex combination.",
            {"valid": valid, "sum": sum(weights), "nonnegative": nonnegative},
            0.99,
        )
        return answer, [Step("Check weights are nonnegative and sum to 1", str(valid))]

    def _solve_jensen_two_point(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        x = sp.Symbol("x")
        expr = self._to_expr(p.data["function"])
        f = sp.lambdify(x, expr, "math")

        lam = p.data["lambda"]
        x1 = p.data["x1"]
        x2 = p.data["x2"]
        mixed_x = lam * x1 + (1 - lam) * x2
        left = float(f(mixed_x))
        right = float(lam * f(x1) + (1 - lam) * f(x2))
        holds = left <= right + 1e-10

        answer = self._answer(
            "jensen_inequality",
            "Evaluated Jensen inequality numerically for two-point mixture.",
            {"left": left, "right": right, "holds": holds},
            0.97,
        )
        return answer, [Step("Compute both sides of Jensen inequality", f"left={left}, right={right}")]

    def _solve_quadratic_convexity(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        a = p.data["a"]
        is_convex = a >= 0
        is_strict = a > 0
        answer = self._answer(
            "quadratic_convexity",
            "Checked convexity of f(x)=a*x^2+b*x+c.",
            {"is_convex": is_convex, "is_strictly_convex": is_strict, "second_derivative": 2 * a},
            0.99,
        )
        return answer, [Step("For quadratic, convex iff second derivative 2a>=0", str(is_convex))]

    def _solve_quadratic_strong_convexity(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        a = p.data["a"]
        mu = 2 * a if a > 0 else 0.0
        strong = mu > 0
        answer = self._answer(
            "strong_convexity",
            "Computed strong convexity parameter for f(x)=a*x^2.",
            {"is_strongly_convex": strong, "mu": mu},
            0.99,
        )
        return answer, [Step("For f=a*x^2, Hessian is 2a, so mu=2a if a>0", str(mu))]

    def _solve_quadratic_minimizer(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        if a <= 0:
            raise ValueError("Quadratic minimizer here expects a>0 for convex finite minimum.")
        x_star = -b / (2 * a)
        f_star = a * x_star**2 + b * x_star + p.data["c"]
        answer = self._answer(
            "quadratic_minimizer",
            "Computed minimizer of convex quadratic a*x^2+b*x+c.",
            {"x_star": x_star, "f_star": f_star},
            0.99,
        )
        return answer, [Step("Set derivative 2a*x+b=0", f"x*={x_star}")]

    def _solve_absolute_value_subgradient(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        x = p.data["x"]
        if x > 0:
            subgradient: Any = [1.0]
        elif x < 0:
            subgradient = [-1.0]
        else:
            subgradient = "[-1, 1]"

        answer = self._answer(
            "absolute_value_subgradient",
            "Computed subgradient set for f(x)=|x|.",
            {"subgradient": subgradient},
            0.99,
        )
        return answer, [Step("Use sign(x) for x!=0 and interval [-1,1] at x=0", str(subgradient))]

    def _solve_projection_interval(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        projection = min(max(p.data["value"], lower), upper)
        answer = self._answer(
            "projection_interval",
            "Projected scalar onto closed interval.",
            {"projection": projection},
            0.99,
        )
        return answer, [Step("Clamp value into [lower, upper]", str(projection))]

    def _solve_distance_interval(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        projection = min(max(p.data["value"], lower), upper)
        distance = abs(p.data["value"] - projection)
        answer = self._answer(
            "distance_interval",
            "Computed Euclidean distance from scalar to interval.",
            {"distance": distance, "projection": projection},
            0.99,
        )
        return answer, [Step("Distance equals |x - projection|", str(distance))]

    def _solve_projection_box(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        point = p.data["point"]
        lower = p.data["lower"]
        upper = p.data["upper"]

        if len(point) != 2 or len(lower) != 2 or len(upper) != 2:
            raise ValueError("Projection box expects 2D point, lower, and upper bounds.")
        if any(lo > hi for lo, hi in zip(lower, upper)):
            raise ValueError("Each lower bound must be <= upper bound.")

        projection = [min(max(x, lo), hi) for x, lo, hi in zip(point, lower, upper)]
        distance = math.sqrt(sum((x - p_) ** 2 for x, p_ in zip(point, projection)))

        answer = self._answer(
            "projection_box_2d",
            "Projected point onto axis-aligned 2D box.",
            {"projection": projection, "distance": distance},
            0.99,
        )
        return answer, [Step("Clamp each coordinate into interval bounds", str(projection))]

    def _solve_support_interval(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        y = p.data["direction"]
        value = y * upper if y >= 0 else y * lower
        maximizer = upper if y >= 0 else lower
        answer = self._answer(
            "support_function_interval",
            "Computed support function sigma_C(y)=sup_{x in C} yx for interval C.",
            {"support": value, "maximizer": maximizer},
            0.99,
        )
        return answer, [Step("Maximize linear function over interval endpoint", str(value))]

    def _solve_indicator_interval(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        inside = lower <= p.data["value"] <= upper
        indicator = 0.0 if inside else math.inf
        answer = self._answer(
            "indicator_interval",
            "Evaluated indicator function of interval.",
            {"indicator": indicator, "inside": inside},
            0.99,
        )
        return answer, [Step("Indicator is 0 inside set and +inf outside", str(indicator))]

    def _solve_conjugate_quadratic(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        a = p.data["coefficient"]
        y = p.data["y"]
        value = y**2 / (4 * a)
        x_star = y / (2 * a)
        answer = self._answer(
            "convex_conjugate_quadratic",
            "Computed conjugate of f(x)=a*x^2 as f*(y)=y^2/(4a).",
            {"conjugate": value, "argmax_x": x_star},
            0.99,
        )
        return answer, [Step("Maximize x*y-a*x^2 over x", str(value))]

    def _solve_quadratic_lipschitz_gradient(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        a = p.data["a"]
        L = abs(2 * a)
        answer = self._answer(
            "lipschitz_gradient_quadratic",
            "Computed gradient Lipschitz constant for f(x)=a*x^2.",
            {"L": L},
            0.99,
        )
        return answer, [Step("Gradient is 2a*x, Lipschitz constant |2a|", str(L))]

    def _solve_first_order_optimality(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        optimal = p.data["gradient_norm"] <= p.data["tolerance"]
        answer = self._answer(
            "first_order_optimality",
            "Checked approximate first-order optimality from gradient norm.",
            {
                "approximately_optimal": optimal,
                "gradient_norm": p.data["gradient_norm"],
                "tolerance": p.data["tolerance"],
            },
            0.99,
        )
        return answer, [Step("Check ||grad f|| <= tolerance", str(optimal))]

    def _solve_feasible_interval(self, p: ConvexAnalysisProblem) -> tuple[ConvexAnalysisAnswer, list[Step]]:
        lower, upper = self._validate_interval(p.data["lower"], p.data["upper"])
        feasible = lower <= p.data["value"] <= upper
        answer = self._answer(
            "feasible_interval",
            "Checked feasibility of scalar interval constraint.",
            {"feasible": feasible},
            0.99,
        )
        return answer, [Step("Feasible iff lower<=x<=upper", str(feasible))]

    def _expected_value(self, p: ConvexAnalysisProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["convex_analysis"])}

        if p.kind == "convex_combination_1d":
            return {"key": "value", "value": d["lambda"] * d["x"] + (1 - d["lambda"]) * d["y"]}

        if p.kind == "is_convex_weights":
            valid = all(w >= -self.EPSILON for w in d["weights"]) and math.isclose(sum(d["weights"]), 1.0, rel_tol=1e-9, abs_tol=1e-9)
            return {"key": "valid", "value": valid}

        if p.kind == "jensen_two_point":
            x = sp.Symbol("x")
            expr = self._to_expr(d["function"])
            f = sp.lambdify(x, expr, "math")
            lam = d["lambda"]
            left = float(f(lam * d["x1"] + (1 - lam) * d["x2"]))
            right = float(lam * f(d["x1"]) + (1 - lam) * f(d["x2"]))
            return {"key": "holds", "value": left <= right + 1e-10}

        if p.kind == "quadratic_convexity":
            return {"key": "is_convex", "value": d["a"] >= 0}

        if p.kind == "quadratic_strong_convexity":
            return {"key": "mu", "value": 2 * d["a"] if d["a"] > 0 else 0.0}

        if p.kind == "quadratic_minimizer":
            return {"key": "x_star", "value": -d["b"] / (2 * d["a"])}

        if p.kind == "absolute_value_subgradient":
            if d["x"] > 0:
                value: Any = [1.0]
            elif d["x"] < 0:
                value = [-1.0]
            else:
                value = "[-1, 1]"
            return {"key": "subgradient", "value": value}

        if p.kind == "projection_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            return {"key": "projection", "value": min(max(d["value"], lower), upper)}

        if p.kind == "distance_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            projection = min(max(d["value"], lower), upper)
            return {"key": "distance", "value": abs(d["value"] - projection)}

        if p.kind == "projection_box_2d":
            projection = [min(max(x, lo), hi) for x, lo, hi in zip(d["point"], d["lower"], d["upper"])]
            return {"key": "projection", "value": projection}

        if p.kind == "support_function_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            support = d["direction"] * upper if d["direction"] >= 0 else d["direction"] * lower
            return {"key": "support", "value": support}

        if p.kind == "indicator_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            inside = lower <= d["value"] <= upper
            return {"key": "indicator", "value": 0.0 if inside else math.inf}

        if p.kind == "conjugate_quadratic":
            return {"key": "conjugate", "value": d["y"] ** 2 / (4 * d["coefficient"])}

        if p.kind == "quadratic_lipschitz_gradient":
            return {"key": "L", "value": abs(2 * d["a"])}

        if p.kind == "first_order_optimality_check":
            return {"key": "approximately_optimal", "value": d["gradient_norm"] <= d["tolerance"]}

        if p.kind == "feasible_interval":
            lower, upper = self._validate_interval(d["lower"], d["upper"])
            return {"key": "feasible", "value": lower <= d["value"] <= upper}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ConvexAnalysisAnswer:
        return ConvexAnalysisAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Euclidean geometry is assumed unless stated otherwise.",
                "Convex combinations use weights in [0,1] or nonnegative weights summing to 1.",
                "Quadratic formulas are for scalar quadratics unless otherwise specified.",
                "Projection formulas are Euclidean projections onto closed convex sets.",
                "Optimization checks are first-order baseline checks for convex problems.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Fenchel duality, KKT conditions, proximal operators, separation theorems, or convex optimization solvers."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ConvexAnalysisProblem:
        if isinstance(problem, ConvexAnalysisProblem):
            return problem
        return ConvexAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        x = sp.Symbol("x")
        return sp.sympify(expression.replace("^", "**"), locals={"x": x})

    @staticmethod
    def _validate_interval(lower: float, upper: float) -> tuple[float, float]:
        if upper < lower:
            raise ValueError("Interval requires lower <= upper.")
        return lower, upper

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("convex-analysis", "convex analysis")
            .replace("first-order", "first order")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value for anchors {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected non-negative value for anchors {anchors}, got {value}.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        values = [
            float(item)
            for item in re.findall(
                r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?",
                query[idx + len(phrase) :],
            )
        ]

        if not values:
            raise ValueError(f"No vector values found after {phrase}.")

        return values

    @staticmethod
    def _extract_pair_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find pair phrase: {phrase}")

        values = [
            float(item)
            for item in re.findall(
                r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?",
                query[idx + len(phrase) :],
            )
        ]

        if len(values) < 2:
            raise ValueError(f"Expected two numbers after {phrase}.")

        return values[:2]

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_idx = low.find(start.lower())
        if start_idx == -1:
            raise ValueError(f"Could not find start token: {start}")

        expr_start = start_idx + len(start)
        end_idx = low.find(end.lower(), expr_start)
        if end_idx == -1 or end_idx <= expr_start:
            raise ValueError(f"Could not extract expression between {start} and {end}.")

        expr = raw[expr_start:end_idx].strip()
        if not expr:
            raise ValueError("Extracted expression is empty.")
        return expr

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "convex analysis": "convex_analysis",
            "convex set": "convex_set",
            "convex function": "convex_function",
            "convex combination": "convex_combination",
            "jensen": "jensen_inequality",
            "epigraph": "epigraph",
            "subgradient": "subgradient",
            "projection": "projection",
            "support": "support_function",
            "indicator": "indicator_function",
            "conjugate": "convex_conjugate",
            "strong convex": "strong_convexity",
            "lipschitz gradient": "lipschitz_gradient",
            "optimality": "optimality_condition",
            "feasible": "feasibility",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "convex_analysis"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        if actual == math.inf or expected == math.inf:
            return actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))

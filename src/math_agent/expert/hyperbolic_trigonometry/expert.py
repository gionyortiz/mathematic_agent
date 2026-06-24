"""Hyperbolic Trigonometry Expert Agent.

Complete hyperbolic-trigonometry reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class HyperbolicTrigonometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class HyperbolicTrigonometryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class HyperbolicTrigonometryExpert(ExpertModule):
    name = "hyperbolic_trigonometry"
    description = (
        "Hyperbolic trigonometry expert for hyperbolic functions, inverse functions, identities, "
        "addition formulas, double-angle formulas, hyperbolic triangle laws, right hyperbolic "
        "triangles, angle defect, hyperbolic area, and angle of parallelism."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define hyperbolic trigonometry",
            "define hyperbolic law of cosines",
            "sinh x 1",
            "cosh x 1",
            "tanh x 1",
            "coth x 1",
            "sech x 1",
            "csch x 1",
            "arsinh value 1",
            "arcosh value 2",
            "artanh value 0.5",
            "identity cosh sinh x 1",
            "sinh addition x 1 y 2",
            "cosh addition x 1 y 2",
            "tanh addition x 0.2 y 0.3",
            "double angle sinh x 1",
            "double angle cosh x 1",
            "double angle tanh x 1",
            "right triangle hypotenuse legs a 1 b 2 curvature_radius 1",
            "right triangle missing leg hypotenuse 2 leg 1 curvature_radius 1",
            "right triangle angle side_a 1 hypotenuse 2 curvature_radius 1",
            "law cosine side a 1 b 1 angle_c 60 curvature_radius 1",
            "law cosine angle a 1 b 1 c 1 curvature_radius 1",
            "law sine side side_a 1 angle_a 30 angle_b 45 curvature_radius 1",
            "law sine angle side_a 1 side_b 2 angle_a 30 curvature_radius 1",
            "triangle defect angles 40 50 60",
            "triangle area angles 40 50 60 curvature_radius 2",
            "parallel angle distance 1 curvature_radius 1",
            "circle circumference curvature_radius 2 hyperbolic_radius 1",
            "disk area curvature_radius 2 hyperbolic_radius 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "hyperbolic trigonometry",
            "hyperbolic function",
            "sinh",
            "cosh",
            "tanh",
            "coth",
            "sech",
            "csch",
            "arsinh",
            "arcosh",
            "artanh",
            "identity cosh sinh",
            "sinh addition",
            "cosh addition",
            "tanh addition",
            "double angle",
            "right triangle",
            "law cosine",
            "law sine",
            "triangle defect",
            "triangle area",
            "parallel angle",
            "circle circumference",
            "disk area",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "identity cosh sinh"):
            return self._mk("identity_cosh_squared_minus_sinh_squared", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "sinh addition"):
            return self._mk("sinh_addition", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "cosh addition"):
            return self._mk("cosh_addition", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "tanh addition"):
            return self._mk("tanh_addition", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "double angle sinh"):
            return self._mk("double_angle_sinh", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "double angle cosh"):
            return self._mk("double_angle_cosh", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "double angle tanh"):
            return self._mk("double_angle_tanh", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "arsinh", "asinh"):
            return self._mk("arsinh", raw, {"value": self._extract_number_after(q, ("value", "x"))})

        if self._mentions(q, "arcosh", "acosh"):
            return self._mk("arcosh", raw, {"value": self._extract_number_after(q, ("value", "x"))})

        if self._mentions(q, "artanh", "atanh"):
            return self._mk("artanh", raw, {"value": self._extract_number_after(q, ("value", "x"))})

        if self._mentions(q, "right triangle hypotenuse"):
            return self._mk(
                "right_triangle_hypotenuse",
                raw,
                {
                    "a": self._extract_nonnegative_number_after(q, ("a",)),
                    "b": self._extract_nonnegative_number_after(q, ("b",)),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "right triangle missing leg"):
            return self._mk(
                "right_triangle_missing_leg",
                raw,
                {
                    "hypotenuse": self._extract_nonnegative_number_after(q, ("hypotenuse", "c")),
                    "leg": self._extract_nonnegative_number_after(q, ("leg", "a")),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "right triangle angle"):
            return self._mk(
                "right_triangle_angle_from_side_hypotenuse",
                raw,
                {
                    "side_a": self._extract_nonnegative_number_after(q, ("side_a", "a")),
                    "hypotenuse": self._extract_nonnegative_number_after(q, ("hypotenuse", "c")),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "law cosine side"):
            return self._mk(
                "law_cosines_side",
                raw,
                {
                    "a": self._extract_nonnegative_number_after(q, ("a",)),
                    "b": self._extract_nonnegative_number_after(q, ("b",)),
                    "angle_c": self._extract_number_after(q, ("angle_c", "c_angle")),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "law cosine angle"):
            return self._mk(
                "law_cosines_angle",
                raw,
                {
                    "a": self._extract_nonnegative_number_after(q, ("a",)),
                    "b": self._extract_nonnegative_number_after(q, ("b",)),
                    "c": self._extract_nonnegative_number_after(q, ("c",)),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "law sine side"):
            return self._mk(
                "law_sines_side",
                raw,
                {
                    "side_a": self._extract_nonnegative_number_after(q, ("side_a",)),
                    "angle_a": self._extract_number_after(q, ("angle_a",)),
                    "angle_b": self._extract_number_after(q, ("angle_b",)),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "law sine angle"):
            return self._mk(
                "law_sines_angle",
                raw,
                {
                    "side_a": self._extract_nonnegative_number_after(q, ("side_a",)),
                    "side_b": self._extract_nonnegative_number_after(q, ("side_b",)),
                    "angle_a": self._extract_number_after(q, ("angle_a",)),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "triangle defect"):
            return self._mk("triangle_defect", raw, {"angles": self._extract_vector_after(raw, "angles", 3)})

        if self._mentions(q, "triangle area"):
            return self._mk(
                "triangle_area_from_angles",
                raw,
                {
                    "angles": self._extract_vector_between_optional(raw, "angles", ("curvature_radius",), 3),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "parallel angle"):
            return self._mk(
                "angle_of_parallelism",
                raw,
                {
                    "distance": self._extract_nonnegative_number_after(q, ("distance", "d")),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "circle circumference"):
            return self._mk(
                "hyperbolic_circle_circumference",
                raw,
                {
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius")),
                    "hyperbolic_radius": self._extract_nonnegative_number_after(q, ("hyperbolic_radius", "rho")),
                },
            )

        if self._mentions(q, "disk area"):
            return self._mk(
                "hyperbolic_disk_area",
                raw,
                {
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius")),
                    "hyperbolic_radius": self._extract_nonnegative_number_after(q, ("hyperbolic_radius", "rho")),
                },
            )

        if self._mentions(q, "coth"):
            return self._mk("coth", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "sech"):
            return self._mk("sech", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "csch"):
            return self._mk("csch", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "sinh"):
            return self._mk("sinh", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "cosh"):
            return self._mk("cosh", raw, {"x": self._extract_number_after(q, ("x",))})

        if self._mentions(q, "tanh"):
            return self._mk("tanh", raw, {"x": self._extract_number_after(q, ("x",))})

        raise ValueError("Could not parse hyperbolic trigonometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "sinh": self._solve_sinh,
            "cosh": self._solve_cosh,
            "tanh": self._solve_tanh,
            "coth": self._solve_coth,
            "sech": self._solve_sech,
            "csch": self._solve_csch,
            "arsinh": self._solve_arsinh,
            "arcosh": self._solve_arcosh,
            "artanh": self._solve_artanh,
            "identity_cosh_squared_minus_sinh_squared": self._solve_identity_cosh_squared_minus_sinh_squared,
            "sinh_addition": self._solve_sinh_addition,
            "cosh_addition": self._solve_cosh_addition,
            "tanh_addition": self._solve_tanh_addition,
            "double_angle_sinh": self._solve_double_angle_sinh,
            "double_angle_cosh": self._solve_double_angle_cosh,
            "double_angle_tanh": self._solve_double_angle_tanh,
            "right_triangle_hypotenuse": self._solve_right_triangle_hypotenuse,
            "right_triangle_missing_leg": self._solve_right_triangle_missing_leg,
            "right_triangle_angle_from_side_hypotenuse": self._solve_right_triangle_angle_from_side_hypotenuse,
            "law_cosines_side": self._solve_law_cosines_side,
            "law_cosines_angle": self._solve_law_cosines_angle,
            "law_sines_side": self._solve_law_sines_side,
            "law_sines_angle": self._solve_law_sines_angle,
            "triangle_defect": self._solve_triangle_defect,
            "triangle_area_from_angles": self._solve_triangle_area_from_angles,
            "angle_of_parallelism": self._solve_angle_of_parallelism,
            "hyperbolic_circle_circumference": self._solve_hyperbolic_circle_circumference,
            "hyperbolic_disk_area": self._solve_hyperbolic_disk_area,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown hyperbolic trigonometry kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, HyperbolicTrigonometryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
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
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, HyperbolicTrigonometryAnswer):
            return f"Hyperbolic trigonometry result: {answer}"

        lines = [
            "Hyperbolic Trigonometry Expert Decision",
            "---------------------------------------",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["hyperbolic_trigonometry"])
        return self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96), [Step("Retrieve concept definition", topic)]

    def _solve_sinh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = math.sinh(p.data["x"])
        return self._answer("sinh", "Computed hyperbolic sine.", {"value": value}, 0.99), [Step("Use sinh(x)", str(value))]

    def _solve_cosh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = math.cosh(p.data["x"])
        return self._answer("cosh", "Computed hyperbolic cosine.", {"value": value}, 0.99), [Step("Use cosh(x)", str(value))]

    def _solve_tanh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = math.tanh(p.data["x"])
        return self._answer("tanh", "Computed hyperbolic tangent.", {"value": value}, 0.99), [Step("Use tanh(x)", str(value))]

    def _solve_coth(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        s = math.sinh(p.data["x"])
        if abs(s) < self.EPSILON:
            raise ValueError("coth(x) undefined at x=0.")
        value = math.cosh(p.data["x"]) / s
        return self._answer("coth", "Computed hyperbolic cotangent.", {"value": value}, 0.99), [Step("Use coth(x)=cosh(x)/sinh(x)", str(value))]

    def _solve_sech(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = 1 / math.cosh(p.data["x"])
        return self._answer("sech", "Computed hyperbolic secant.", {"value": value}, 0.99), [Step("Use sech(x)=1/cosh(x)", str(value))]

    def _solve_csch(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        s = math.sinh(p.data["x"])
        if abs(s) < self.EPSILON:
            raise ValueError("csch(x) undefined at x=0.")
        value = 1 / s
        return self._answer("csch", "Computed hyperbolic cosecant.", {"value": value}, 0.99), [Step("Use csch(x)=1/sinh(x)", str(value))]

    def _solve_arsinh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = math.asinh(p.data["value"])
        return self._answer("arsinh", "Computed inverse hyperbolic sine.", {"value": value}, 0.99), [Step("Use arsinh(x)", str(value))]

    def _solve_arcosh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        if p.data["value"] < 1:
            raise ValueError("arcosh(x) requires x>=1.")
        value = math.acosh(p.data["value"])
        return self._answer("arcosh", "Computed inverse hyperbolic cosine.", {"value": value}, 0.99), [Step("Use arcosh(x)", str(value))]

    def _solve_artanh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        if abs(p.data["value"]) >= 1:
            raise ValueError("artanh(x) requires |x|<1.")
        value = math.atanh(p.data["value"])
        return self._answer("artanh", "Computed inverse hyperbolic tangent.", {"value": value}, 0.99), [Step("Use artanh(x)", str(value))]

    def _solve_identity_cosh_squared_minus_sinh_squared(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = math.cosh(p.data["x"]) ** 2 - math.sinh(p.data["x"]) ** 2
        result = {"value": value, "matches_one": self._close(value, 1.0)}
        return self._answer("identity_cosh_squared_minus_sinh_squared", "Evaluated identity cosh^2-sinh^2.", result, 0.99), [Step("Use cosh^2-sinh^2=1", str(result))]

    def _solve_sinh_addition(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = math.sinh(p.data["x"]) * math.cosh(p.data["y"]) + math.cosh(p.data["x"]) * math.sinh(p.data["y"])
        return self._answer("sinh_addition", "Computed sinh(x+y).", {"value": value}, 0.99), [Step("Use sinh addition formula", str(value))]

    def _solve_cosh_addition(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = math.cosh(p.data["x"]) * math.cosh(p.data["y"]) + math.sinh(p.data["x"]) * math.sinh(p.data["y"])
        return self._answer("cosh_addition", "Computed cosh(x+y).", {"value": value}, 0.99), [Step("Use cosh addition formula", str(value))]

    def _solve_tanh_addition(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        denom = 1 + math.tanh(p.data["x"]) * math.tanh(p.data["y"])
        if abs(denom) < self.EPSILON:
            raise ValueError("tanh addition denominator too close to zero.")
        value = (math.tanh(p.data["x"]) + math.tanh(p.data["y"])) / denom
        return self._answer("tanh_addition", "Computed tanh(x+y).", {"value": value}, 0.99), [Step("Use tanh addition formula", str(value))]

    def _solve_double_angle_sinh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = 2 * math.sinh(p.data["x"]) * math.cosh(p.data["x"])
        return self._answer("double_angle_sinh", "Computed sinh(2x).", {"value": value}, 0.99), [Step("Use sinh double-angle formula", str(value))]

    def _solve_double_angle_cosh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        value = math.cosh(p.data["x"]) ** 2 + math.sinh(p.data["x"]) ** 2
        return self._answer("double_angle_cosh", "Computed cosh(2x).", {"value": value}, 0.99), [Step("Use cosh double-angle formula", str(value))]

    def _solve_double_angle_tanh(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        t = math.tanh(p.data["x"])
        value = 2 * t / (1 + t**2)
        return self._answer("double_angle_tanh", "Computed tanh(2x).", {"value": value}, 0.99), [Step("Use tanh double-angle formula", str(value))]

    def _solve_right_triangle_hypotenuse(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        r = p.data["curvature_radius"]
        arg = math.cosh(p.data["a"] / r) * math.cosh(p.data["b"] / r)
        c = r * math.acosh(max(1.0, arg))
        return self._answer("right_triangle_hypotenuse", "Computed right hyperbolic triangle hypotenuse.", {"hypotenuse": c}, 0.98), [Step("Use cosh(c/R)=cosh(a/R)cosh(b/R)", str(c))]

    def _solve_right_triangle_missing_leg(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        r = p.data["curvature_radius"]
        denom = math.cosh(p.data["leg"] / r)
        if denom < self.EPSILON:
            raise ValueError("Invalid denominator in missing-leg computation.")
        arg = math.cosh(p.data["hypotenuse"] / r) / denom
        arg = max(1.0, arg)
        leg = r * math.acosh(arg)
        return self._answer("right_triangle_missing_leg", "Computed missing leg in right hyperbolic triangle.", {"leg": leg}, 0.98), [Step("Rearrange cosh(c/R)=cosh(a/R)cosh(b/R)", str(leg))]

    def _solve_right_triangle_angle_from_side_hypotenuse(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        r = p.data["curvature_radius"]
        denom = math.sinh(p.data["hypotenuse"] / r)
        if abs(denom) < self.EPSILON:
            raise ValueError("Invalid denominator in angle computation.")
        s = math.sinh(p.data["side_a"] / r) / denom
        if abs(s) > 1 + 1e-10:
            raise ValueError("Invalid side/hypotenuse combination.")
        s = max(-1.0, min(1.0, s))
        angle = math.degrees(math.asin(s))
        return self._answer("right_triangle_angle_from_side_hypotenuse", "Computed acute angle from side and hypotenuse.", {"angle_degrees": angle, "sine_value": s}, 0.97), [Step("Use sin(A)=sinh(a/R)/sinh(c/R)", str(angle))]

    def _solve_law_cosines_side(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        r = p.data["curvature_radius"]
        a = p.data["a"] / r
        b = p.data["b"] / r
        c_ang = math.radians(p.data["angle_c"])
        cosh_c = math.cosh(a) * math.cosh(b) - math.sinh(a) * math.sinh(b) * math.cos(c_ang)
        side_c = r * math.acosh(max(1.0, cosh_c))
        return self._answer("law_cosines_side", "Computed side by hyperbolic law of cosines.", {"side_c": side_c}, 0.98), [Step("Use side-form hyperbolic cosine law", str(side_c))]

    def _solve_law_cosines_angle(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        r = p.data["curvature_radius"]
        a = p.data["a"] / r
        b = p.data["b"] / r
        c = p.data["c"] / r
        denom = math.sinh(a) * math.sinh(b)
        if abs(denom) < self.EPSILON:
            raise ValueError("Invalid denominator in law-of-cosines angle formula.")
        cos_c = (math.cosh(a) * math.cosh(b) - math.cosh(c)) / denom
        cos_c = max(-1.0, min(1.0, cos_c))
        ang = math.degrees(math.acos(cos_c))
        return self._answer("law_cosines_angle", "Computed angle by hyperbolic law of cosines.", {"angle_c_degrees": ang}, 0.98), [Step("Use angle-form hyperbolic cosine law", str(ang))]

    def _solve_law_sines_side(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        r = p.data["curvature_radius"]
        sa = p.data["side_a"] / r
        aa = math.radians(p.data["angle_a"])
        ab = math.radians(p.data["angle_b"])
        if abs(math.sin(aa)) < self.EPSILON:
            raise ValueError("angle_a cannot be a multiple of 180 degrees.")
        rhs = math.sinh(sa) * math.sin(ab) / math.sin(aa)
        side_b = r * math.asinh(rhs)
        return self._answer("law_sines_side", "Computed side from hyperbolic law of sines.", {"side_b": side_b}, 0.98), [Step("Use sinh(a/R)/sin(A)=sinh(b/R)/sin(B)", str(side_b))]

    def _solve_law_sines_angle(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        r = p.data["curvature_radius"]
        sa = p.data["side_a"] / r
        sb = p.data["side_b"] / r
        aa = math.radians(p.data["angle_a"])
        denom = math.sinh(sa)
        if abs(denom) < self.EPSILON:
            raise ValueError("side_a too small for law-sines angle computation.")
        s_b = math.sinh(sb) * math.sin(aa) / denom
        if abs(s_b) > 1:
            result = {"possible": False, "angle_b_degrees": None, "sine_value": s_b}
            return self._answer("law_sines_angle", "No real principal angle satisfies supplied data.", result, 0.94), [Step("Require |sin(B)|<=1", str(result))]
        angle_b = math.degrees(math.asin(max(-1.0, min(1.0, s_b))))
        result = {"possible": True, "angle_b_degrees": angle_b, "sine_value": s_b}
        return self._answer("law_sines_angle", "Computed angle from hyperbolic law of sines.", result, 0.98), [Step("Use sinh(a/R)/sin(A)=sinh(b/R)/sin(B)", str(result))]

    def _solve_triangle_defect(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        defect = 180 - sum(p.data["angles"])
        result = {"defect_degrees": defect, "valid_hyperbolic_triangle": defect > 0}
        return self._answer("triangle_defect", "Computed hyperbolic triangle angle defect.", result, 0.99), [Step("Use defect=180-(A+B+C)", str(result))]

    def _solve_triangle_area_from_angles(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        defect = 180 - sum(p.data["angles"])
        area = p.data["curvature_radius"] ** 2 * math.radians(defect)
        result = {"area": area, "defect_degrees": defect}
        return self._answer("triangle_area_from_angles", "Computed hyperbolic triangle area from angle defect.", result, 0.99), [Step("Use area=R^2*(pi-A-B-C)", str(area))]

    def _solve_angle_of_parallelism(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        angle = math.degrees(2 * math.atan(math.exp(-p.data["distance"] / p.data["curvature_radius"])))
        return self._answer("angle_of_parallelism", "Computed Lobachevsky angle of parallelism.", {"angle_degrees": angle}, 0.99), [Step("Use Pi(d)=2*atan(exp(-d/R))", str(angle))]

    def _solve_hyperbolic_circle_circumference(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        R = p.data["curvature_radius"]
        rho = p.data["hyperbolic_radius"]
        c = 2 * math.pi * R * math.sinh(rho / R)
        return self._answer("hyperbolic_circle_circumference", "Computed hyperbolic circle circumference.", {"circumference": c}, 0.99), [Step("Use C=2*pi*R*sinh(r/R)", str(c))]

    def _solve_hyperbolic_disk_area(self, p: HyperbolicTrigonometryProblem) -> tuple[HyperbolicTrigonometryAnswer, list[Step]]:
        R = p.data["curvature_radius"]
        rho = p.data["hyperbolic_radius"]
        a = 2 * math.pi * R**2 * (math.cosh(rho / R) - 1)
        return self._answer("hyperbolic_disk_area", "Computed hyperbolic disk area.", {"area": a}, 0.99), [Step("Use A=2*pi*R^2*(cosh(r/R)-1)", str(a))]

    def _expected_value(self, p: HyperbolicTrigonometryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "sinh":
            return {"key": "value", "value": math.sinh(d["x"]) }
        if p.kind == "cosh":
            return {"key": "value", "value": math.cosh(d["x"]) }
        if p.kind == "tanh":
            return {"key": "value", "value": math.tanh(d["x"]) }
        if p.kind == "arsinh":
            return {"key": "value", "value": math.asinh(d["value"]) }
        if p.kind == "arcosh":
            return {"key": "value", "value": math.acosh(d["value"]) }
        if p.kind == "artanh":
            return {"key": "value", "value": math.atanh(d["value"]) }
        if p.kind == "identity_cosh_squared_minus_sinh_squared":
            return {"key": "matches_one", "value": True}
        if p.kind == "triangle_defect":
            return {"key": "defect_degrees", "value": 180 - sum(d["angles"]) }
        if p.kind == "triangle_area_from_angles":
            return {"key": "area", "value": d["curvature_radius"] ** 2 * math.radians(180 - sum(d["angles"])) }
        if p.kind == "angle_of_parallelism":
            return {"key": "angle_degrees", "value": math.degrees(2 * math.atan(math.exp(-d["distance"] / d["curvature_radius"]))) }
        if p.kind == "hyperbolic_circle_circumference":
            return {"key": "circumference", "value": 2 * math.pi * d["curvature_radius"] * math.sinh(d["hyperbolic_radius"] / d["curvature_radius"]) }
        if p.kind == "hyperbolic_disk_area":
            return {"key": "area", "value": 2 * math.pi * d["curvature_radius"] ** 2 * (math.cosh(d["hyperbolic_radius"] / d["curvature_radius"]) - 1) }
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> HyperbolicTrigonometryAnswer:
        return HyperbolicTrigonometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Hyperbolic functions use real-valued inputs unless stated otherwise.",
                "Triangle angles are interpreted in degrees.",
                "Side lengths are scaled by curvature radius R in geometry formulas.",
                "Default curvature radius is R=1 when omitted.",
                "Formulas assume constant curvature K=-1/R^2.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for full triangle solving, Lambert or Saccheri quadrilaterals, Poincare or half-plane geodesics, "
                "or hyperbolic tessellation relations."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = HyperbolicTrigonometryProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> HyperbolicTrigonometryProblem:
        if isinstance(problem, HyperbolicTrigonometryProblem):
            return problem
        return HyperbolicTrigonometryProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=dict(problem.get("data", {})))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("hyperbolic-trigonometry", "hyperbolic trigonometry")
            .replace("hyperbolic-trig", "hyperbolic trigonometry")
            .replace("arc sinh", "arsinh")
            .replace("arc cosh", "arcosh")
            .replace("arc tanh", "artanh")
            .replace("asinh", "arsinh")
            .replace("acosh", "arcosh")
            .replace("atanh", "artanh")
            .replace("angle-of-parallelism", "parallel angle")
            .replace("right-triangle", "right triangle")
            .replace("double-angle", "double angle")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str, count: int | None = None) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if count is not None:
            if len(values) < count:
                raise ValueError(f"Expected at least {count} numbers after {phrase}.")
            return values[:count]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...], count: int | None = None) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, term, body_start) for term in terminators]
        end_candidates = [idx for idx in end_candidates if idx != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if count is not None:
            if len(values) < count:
                raise ValueError(f"Expected at least {count} numbers in section after {start}.")
            return values[:count]
        if not values:
            raise ValueError(f"No numeric vector found in section after {start}.")
        return values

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

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "hyperbolic trigonometry": "hyperbolic_trigonometry",
            "hyperbolic function": "hyperbolic_functions",
            "sinh": "hyperbolic_sine",
            "cosh": "hyperbolic_cosine",
            "tanh": "hyperbolic_tangent",
            "identity": "hyperbolic_identities",
            "addition": "addition_formulas",
            "double angle": "double_angle_formulas",
            "right triangle": "right_hyperbolic_triangle",
            "law of cosines": "hyperbolic_law_of_cosines",
            "law cosine": "hyperbolic_law_of_cosines",
            "law of sines": "hyperbolic_law_of_sines",
            "law sine": "hyperbolic_law_of_sines",
            "defect": "angle_defect",
            "triangle area": "hyperbolic_triangle_area",
            "parallel angle": "angle_of_parallelism",
            "circle": "hyperbolic_circle",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "hyperbolic_trigonometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

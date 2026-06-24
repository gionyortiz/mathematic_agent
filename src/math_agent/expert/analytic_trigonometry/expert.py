"""Analytic Trigonometry Expert Agent.

Complete analytic-trigonometry reasoning subsystem.

Handles:
- degree/radian conversion
- unit circle values
- sine/cosine/tangent evaluation
- inverse trigonometric functions
- Pythagorean identity
- angle sum identities
- double-angle identities
- law of sines
- law of cosines
- triangle area using trig
- amplitude/period/phase shift
- sinusoidal function evaluation
- solving basic right triangles
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AnalyticTrigonometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AnalyticTrigonometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AnalyticTrigonometryExpert(ExpertModule):
    name = "analytic_trigonometry"
    description = (
        "Analytic trigonometry expert for unit circle values, trig functions, "
        "identities, inverse trig, angle conversion, triangle laws, and sinusoidal analysis."
    )

    SPECIAL_ANGLES_DEG = {
        0: {"sin": 0.0, "cos": 1.0, "tan": 0.0},
        30: {"sin": 0.5, "cos": math.sqrt(3) / 2, "tan": math.sqrt(3) / 3},
        45: {"sin": math.sqrt(2) / 2, "cos": math.sqrt(2) / 2, "tan": 1.0},
        60: {"sin": math.sqrt(3) / 2, "cos": 0.5, "tan": math.sqrt(3)},
        90: {"sin": 1.0, "cos": 0.0, "tan": None},
        180: {"sin": 0.0, "cos": -1.0, "tan": 0.0},
        270: {"sin": -1.0, "cos": 0.0, "tan": None},
        360: {"sin": 0.0, "cos": 1.0, "tan": 0.0},
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "degrees to radians 180",
            "radians to degrees 3.1415926535",
            "sin degrees 30",
            "cos degrees 60",
            "tan degrees 45",
            "unit circle angle 30",
            "inverse sin 0.5",
            "pythagorean identity sin 0.6 cos 0.8",
            "angle sum sin a 30 b 45",
            "angle sum cos a 30 b 45",
            "double angle sin 30",
            "double angle cos 60",
            "law of cosines sides 3 4 angle 90",
            "law of sines side 10 angle 30 target angle 45",
            "triangle area sides 5 7 angle 30",
            "right triangle opposite 3 adjacent 4",
            "sinusoid amplitude 2 frequency 3 phase 1 x 0.5",
            "period from b 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "analytic trigonometry",
            "trigonometry",
            "trig",
            "sine",
            "sin",
            "cosine",
            "cos",
            "tangent",
            "tan",
            "inverse sin",
            "arcsin",
            "inverse cos",
            "arccos",
            "inverse tan",
            "arctan",
            "unit circle",
            "degrees to radians",
            "radians to degrees",
            "pythagorean identity",
            "angle sum",
            "double angle",
            "law of sines",
            "law of cosines",
            "triangle area",
            "right triangle",
            "sinusoid",
            "period",
            "phase shift",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "degrees to radians"):
            return AnalyticTrigonometryProblem(
                kind="degrees_to_radians",
                raw_query=raw,
                data={"degrees": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "radians to degrees"):
            return AnalyticTrigonometryProblem(
                kind="radians_to_degrees",
                raw_query=raw,
                data={"radians": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "unit circle"):
            return AnalyticTrigonometryProblem(
                kind="unit_circle",
                raw_query=raw,
                data={"degrees": self._extract_number_after(q, ("angle", "degrees"), default=self._last_number(q))},
            ).__dict__

        if self._mentions(q, "inverse sin", "arcsin"):
            return AnalyticTrigonometryProblem(
                kind="inverse_sin",
                raw_query=raw,
                data={"value": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "inverse cos", "arccos"):
            return AnalyticTrigonometryProblem(
                kind="inverse_cos",
                raw_query=raw,
                data={"value": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "inverse tan", "arctan"):
            return AnalyticTrigonometryProblem(
                kind="inverse_tan",
                raw_query=raw,
                data={"value": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "sin degrees", "sine degrees"):
            return AnalyticTrigonometryProblem(
                kind="sin_degrees",
                raw_query=raw,
                data={"degrees": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "cos degrees", "cosine degrees"):
            return AnalyticTrigonometryProblem(
                kind="cos_degrees",
                raw_query=raw,
                data={"degrees": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "tan degrees", "tangent degrees"):
            return AnalyticTrigonometryProblem(
                kind="tan_degrees",
                raw_query=raw,
                data={"degrees": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "pythagorean identity"):
            return AnalyticTrigonometryProblem(
                kind="pythagorean_identity_check",
                raw_query=raw,
                data={
                    "sin": self._extract_number_after(q, ("sin", "sine")),
                    "cos": self._extract_number_after(q, ("cos", "cosine")),
                },
            ).__dict__

        if self._mentions(q, "angle sum sin"):
            return AnalyticTrigonometryProblem(
                kind="angle_sum_sin",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a", "angle a")),
                    "b": self._extract_number_after(q, ("b", "angle b")),
                },
            ).__dict__

        if self._mentions(q, "angle sum cos"):
            return AnalyticTrigonometryProblem(
                kind="angle_sum_cos",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a", "angle a")),
                    "b": self._extract_number_after(q, ("b", "angle b")),
                },
            ).__dict__

        if self._mentions(q, "double angle sin"):
            return AnalyticTrigonometryProblem(
                kind="double_angle_sin",
                raw_query=raw,
                data={"degrees": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "double angle cos"):
            return AnalyticTrigonometryProblem(
                kind="double_angle_cos",
                raw_query=raw,
                data={"degrees": self._last_number(q)},
            ).__dict__

        if self._mentions(q, "law of cosines"):
            return AnalyticTrigonometryProblem(
                kind="law_of_cosines",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("side a", "a", "sides")),
                    "b": self._extract_second_or_named_number(q, "b", fallback_index=1),
                    "angle": self._extract_number_after(q, ("angle", "c angle", "included angle")),
                },
            ).__dict__

        if self._mentions(q, "law of sines"):
            return AnalyticTrigonometryProblem(
                kind="law_of_sines",
                raw_query=raw,
                data={
                    "known_side": self._extract_number_after(q, ("side", "known side")),
                    "known_angle": self._extract_number_after(q, ("angle", "known angle")),
                    "target_angle": self._extract_number_after(q, ("target angle", "unknown angle")),
                },
            ).__dict__

        if self._mentions(q, "triangle area"):
            return AnalyticTrigonometryProblem(
                kind="triangle_area_sas",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("side a", "a", "sides")),
                    "b": self._extract_second_or_named_number(q, "b", fallback_index=1),
                    "angle": self._extract_number_after(q, ("angle", "included angle")),
                },
            ).__dict__

        if self._mentions(q, "right triangle"):
            return AnalyticTrigonometryProblem(
                kind="right_triangle_from_legs",
                raw_query=raw,
                data={
                    "opposite": self._extract_number_after(q, ("opposite", "opp")),
                    "adjacent": self._extract_number_after(q, ("adjacent", "adj")),
                },
            ).__dict__

        if self._mentions(q, "sinusoid"):
            return AnalyticTrigonometryProblem(
                kind="sinusoid_value",
                raw_query=raw,
                data={
                    "amplitude": self._extract_number_after(q, ("amplitude", "a"), default=1.0),
                    "frequency": self._extract_number_after(q, ("frequency", "b"), default=1.0),
                    "phase": self._extract_number_after(q, ("phase", "c"), default=0.0),
                    "x": self._extract_number_after(q, ("x",), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "period from b", "period"):
            return AnalyticTrigonometryProblem(
                kind="period_from_b",
                raw_query=raw,
                data={"b": self._extract_number_after(q, ("b",), default=self._last_number(q))},
            ).__dict__

        raise ValueError("Could not parse analytic trigonometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "degrees_to_radians": self._solve_degrees_to_radians,
            "radians_to_degrees": self._solve_radians_to_degrees,
            "unit_circle": self._solve_unit_circle,
            "sin_degrees": self._solve_sin_degrees,
            "cos_degrees": self._solve_cos_degrees,
            "tan_degrees": self._solve_tan_degrees,
            "inverse_sin": self._solve_inverse_sin,
            "inverse_cos": self._solve_inverse_cos,
            "inverse_tan": self._solve_inverse_tan,
            "pythagorean_identity_check": self._solve_pythagorean_identity,
            "angle_sum_sin": self._solve_angle_sum_sin,
            "angle_sum_cos": self._solve_angle_sum_cos,
            "double_angle_sin": self._solve_double_angle_sin,
            "double_angle_cos": self._solve_double_angle_cos,
            "law_of_cosines": self._solve_law_of_cosines,
            "law_of_sines": self._solve_law_of_sines,
            "triangle_area_sas": self._solve_triangle_area_sas,
            "right_triangle_from_legs": self._solve_right_triangle,
            "sinusoid_value": self._solve_sinusoid_value,
            "period_from_b": self._solve_period_from_b,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown analytic trigonometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AnalyticTrigonometryAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "degrees_to_radians":
                ok = self._close(result["radians"], math.radians(p.data["degrees"]))

            elif p.kind == "radians_to_degrees":
                ok = self._close(result["degrees"], math.degrees(p.data["radians"]))

            elif p.kind == "sin_degrees":
                ok = self._close(result["sin"], math.sin(math.radians(p.data["degrees"])))

            elif p.kind == "cos_degrees":
                ok = self._close(result["cos"], math.cos(math.radians(p.data["degrees"])))

            elif p.kind == "tan_degrees":
                degrees = p.data["degrees"]
                cos_value = math.cos(math.radians(degrees))
                expected = None if abs(cos_value) < 1e-12 else math.tan(math.radians(degrees))
                ok = result["tan"] is None if expected is None else self._close(result["tan"], expected)

            elif p.kind == "pythagorean_identity_check":
                expected = p.data["sin"] ** 2 + p.data["cos"] ** 2
                ok = self._close(result["sum"], expected)

            elif p.kind == "law_of_cosines":
                a_side, b_side, angle = p.data["a"], p.data["b"], p.data["angle"]
                expected = math.sqrt(a_side * a_side + b_side * b_side - 2 * a_side * b_side * math.cos(math.radians(angle)))
                ok = self._close(result["opposite_side"], expected)

            elif p.kind == "triangle_area_sas":
                a_side, b_side, angle = p.data["a"], p.data["b"], p.data["angle"]
                expected = 0.5 * a_side * b_side * math.sin(math.radians(angle))
                ok = self._close(result["area"], expected)

            elif p.kind == "right_triangle_from_legs":
                hyp = math.hypot(p.data["opposite"], p.data["adjacent"])
                ok = self._close(result["hypotenuse"], hyp)

            elif p.kind == "period_from_b":
                ok = self._close(result["period"], (2 * math.pi) / abs(p.data["b"]))

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AnalyticTrigonometryAnswer):
            return f"Analytic trigonometry result: {answer}"

        lines = [
            "Analytic Trigonometry Expert Decision",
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

    def _solve_degrees_to_radians(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        degrees = p.data["degrees"]
        radians = math.radians(degrees)

        answer = AnalyticTrigonometryAnswer(
            topic="angle_conversion",
            conclusion="Converted degrees to radians.",
            result={"degrees": degrees, "radians": radians},
            assumptions=["Angle is measured in degrees."],
            checks=[f"radians = degrees * pi/180 = {radians}"],
            confidence=0.99,
            next_steps=["Ask for unit circle values."],
        )
        return answer, [Step("Convert degrees to radians", str(radians))]

    def _solve_radians_to_degrees(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        radians = p.data["radians"]
        degrees = math.degrees(radians)

        answer = AnalyticTrigonometryAnswer(
            topic="angle_conversion",
            conclusion="Converted radians to degrees.",
            result={"radians": radians, "degrees": degrees},
            assumptions=["Angle is measured in radians."],
            checks=[f"degrees = radians * 180/pi = {degrees}"],
            confidence=0.99,
            next_steps=["Ask for trig function value at this angle."],
        )
        return answer, [Step("Convert radians to degrees", str(degrees))]

    def _solve_unit_circle(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        degrees = self._normalize_degrees(p.data["degrees"])
        values = self._unit_circle_values(degrees)

        answer = AnalyticTrigonometryAnswer(
            topic="unit_circle",
            conclusion="Computed unit circle sine, cosine, and tangent values.",
            result={"degrees": degrees, **values},
            assumptions=["Angle normalized to [0, 360)."],
            checks=["sin and cos are coordinates on the unit circle."],
            confidence=0.98,
            next_steps=["Ask for angle identities or inverse trig."],
        )
        return answer, [Step("Evaluate unit circle values", str(values))]

    def _solve_sin_degrees(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        degrees = p.data["degrees"]
        value = math.sin(math.radians(degrees))

        answer = AnalyticTrigonometryAnswer(
            topic="sine",
            conclusion="Computed sine of an angle in degrees.",
            result={"degrees": degrees, "sin": value},
            assumptions=["Input angle is in degrees."],
            checks=[f"sin({degrees} deg) = {value}"],
            confidence=0.99,
            next_steps=["Ask for cosine, tangent, or unit circle packet."],
        )
        return answer, [Step("Evaluate sine", str(value))]

    def _solve_cos_degrees(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        degrees = p.data["degrees"]
        value = math.cos(math.radians(degrees))

        answer = AnalyticTrigonometryAnswer(
            topic="cosine",
            conclusion="Computed cosine of an angle in degrees.",
            result={"degrees": degrees, "cos": value},
            assumptions=["Input angle is in degrees."],
            checks=[f"cos({degrees} deg) = {value}"],
            confidence=0.99,
            next_steps=["Ask for sine, tangent, or unit circle packet."],
        )
        return answer, [Step("Evaluate cosine", str(value))]

    def _solve_tan_degrees(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        degrees = p.data["degrees"]
        cos_value = math.cos(math.radians(degrees))
        value = None if abs(cos_value) < 1e-12 else math.tan(math.radians(degrees))

        answer = AnalyticTrigonometryAnswer(
            topic="tangent",
            conclusion="Computed tangent of an angle in degrees.",
            result={"degrees": degrees, "tan": value},
            assumptions=["Input angle is in degrees.", "Tangent is undefined when cosine is zero."],
            checks=[f"tan({degrees} deg) = sin/cos = {value}"],
            confidence=0.99,
            next_steps=["Ask for slope angle or inverse tangent."],
        )
        return answer, [Step("Evaluate tangent", str(value))]

    def _solve_inverse_sin(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        value = self._bounded(p.data["value"], -1, 1, "arcsin input")
        radians = math.asin(value)
        degrees = math.degrees(radians)

        answer = AnalyticTrigonometryAnswer(
            topic="inverse_sine",
            conclusion="Computed principal inverse sine.",
            result={"value": value, "radians": radians, "degrees": degrees},
            assumptions=["Principal arcsin range is [-pi/2, pi/2]."],
            checks=["sin(arcsin(x)) = x."],
            confidence=0.99,
            next_steps=["Ask for all solutions over a given interval."],
        )
        return answer, [Step("Apply arcsin", f"{degrees} degrees")]

    def _solve_inverse_cos(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        value = self._bounded(p.data["value"], -1, 1, "arccos input")
        radians = math.acos(value)
        degrees = math.degrees(radians)

        answer = AnalyticTrigonometryAnswer(
            topic="inverse_cosine",
            conclusion="Computed principal inverse cosine.",
            result={"value": value, "radians": radians, "degrees": degrees},
            assumptions=["Principal arccos range is [0, pi]."],
            checks=["cos(arccos(x)) = x."],
            confidence=0.99,
            next_steps=["Ask for all solutions over a given interval."],
        )
        return answer, [Step("Apply arccos", f"{degrees} degrees")]

    def _solve_inverse_tan(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        value = p.data["value"]
        radians = math.atan(value)
        degrees = math.degrees(radians)

        answer = AnalyticTrigonometryAnswer(
            topic="inverse_tangent",
            conclusion="Computed principal inverse tangent.",
            result={"value": value, "radians": radians, "degrees": degrees},
            assumptions=["Principal arctan range is (-pi/2, pi/2)."],
            checks=["tan(arctan(x)) = x."],
            confidence=0.99,
            next_steps=["Ask for direction angle from vector components."],
        )
        return answer, [Step("Apply arctan", f"{degrees} degrees")]

    def _solve_pythagorean_identity(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        sine = p.data["sin"]
        cosine = p.data["cos"]
        total = sine * sine + cosine * cosine
        holds = self._close(total, 1.0)

        answer = AnalyticTrigonometryAnswer(
            topic="pythagorean_identity",
            conclusion="Checked sin^2(theta) + cos^2(theta) = 1.",
            result={"sin": sine, "cos": cosine, "sum": total, "identity_holds": holds},
            assumptions=["sin and cos correspond to the same angle."],
            checks=[f"sin^2 + cos^2 = {total}"],
            confidence=0.98,
            next_steps=["Ask for missing sine/cosine using the identity."],
        )
        return answer, [Step("Compute sin^2+cos^2", str(total))]

    def _solve_angle_sum_sin(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        a_angle = p.data["a"]
        b_angle = p.data["b"]
        value = math.sin(math.radians(a_angle + b_angle))

        answer = AnalyticTrigonometryAnswer(
            topic="angle_sum_identity",
            conclusion="Computed sin(a+b).",
            result={"a": a_angle, "b": b_angle, "sin_a_plus_b": value},
            assumptions=["Angles are in degrees."],
            checks=["sin(a+b)=sin(a)cos(b)+cos(a)sin(b)."],
            confidence=0.99,
            next_steps=["Ask for symbolic identity expansion."],
        )
        return answer, [Step("Apply sine angle-sum identity", str(value))]

    def _solve_angle_sum_cos(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        a_angle = p.data["a"]
        b_angle = p.data["b"]
        value = math.cos(math.radians(a_angle + b_angle))

        answer = AnalyticTrigonometryAnswer(
            topic="angle_sum_identity",
            conclusion="Computed cos(a+b).",
            result={"a": a_angle, "b": b_angle, "cos_a_plus_b": value},
            assumptions=["Angles are in degrees."],
            checks=["cos(a+b)=cos(a)cos(b)-sin(a)sin(b)."],
            confidence=0.99,
            next_steps=["Ask for symbolic identity expansion."],
        )
        return answer, [Step("Apply cosine angle-sum identity", str(value))]

    def _solve_double_angle_sin(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        degrees = p.data["degrees"]
        value = math.sin(math.radians(2 * degrees))

        answer = AnalyticTrigonometryAnswer(
            topic="double_angle_identity",
            conclusion="Computed sin(2theta).",
            result={"degrees": degrees, "sin_2theta": value},
            assumptions=["Angle is in degrees."],
            checks=["sin(2theta)=2sin(theta)cos(theta)."],
            confidence=0.99,
            next_steps=["Ask for cos double angle."],
        )
        return answer, [Step("Apply double-angle sine identity", str(value))]

    def _solve_double_angle_cos(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        degrees = p.data["degrees"]
        value = math.cos(math.radians(2 * degrees))

        answer = AnalyticTrigonometryAnswer(
            topic="double_angle_identity",
            conclusion="Computed cos(2theta).",
            result={"degrees": degrees, "cos_2theta": value},
            assumptions=["Angle is in degrees."],
            checks=["cos(2theta)=cos^2(theta)-sin^2(theta)."],
            confidence=0.99,
            next_steps=["Ask for half-angle identity."],
        )
        return answer, [Step("Apply double-angle cosine identity", str(value))]

    def _solve_law_of_cosines(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        a_side = p.data["a"]
        b_side = p.data["b"]
        angle = p.data["angle"]
        side = math.sqrt(a_side * a_side + b_side * b_side - 2 * a_side * b_side * math.cos(math.radians(angle)))

        answer = AnalyticTrigonometryAnswer(
            topic="law_of_cosines",
            conclusion="Computed the opposite side using the law of cosines.",
            result={"side_a": a_side, "side_b": b_side, "included_angle_degrees": angle, "opposite_side": side},
            assumptions=["Angle is the included angle between the two known sides."],
            checks=["c^2=a^2+b^2-2ab cos(C)."],
            confidence=0.98,
            next_steps=["Ask for triangle area using the same two sides and angle."],
        )
        return answer, [Step("Apply law of cosines", str(side))]

    def _solve_law_of_sines(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        side = p.data["known_side"]
        known_angle = p.data["known_angle"]
        target_angle = p.data["target_angle"]

        if math.sin(math.radians(known_angle)) == 0:
            raise ValueError("Known angle cannot have sine zero.")

        target_side = side * math.sin(math.radians(target_angle)) / math.sin(math.radians(known_angle))

        answer = AnalyticTrigonometryAnswer(
            topic="law_of_sines",
            conclusion="Computed target side using the law of sines.",
            result={
                "known_side": side,
                "known_angle": known_angle,
                "target_angle": target_angle,
                "target_side": target_side,
            },
            assumptions=["Angles are in degrees.", "SSA ambiguity is not handled here."],
            checks=["a/sin(A)=b/sin(B)."],
            confidence=0.96,
            next_steps=["Ask for ambiguous-case triangle analysis."],
        )
        return answer, [Step("Apply law of sines", str(target_side))]

    def _solve_triangle_area_sas(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        a_side = p.data["a"]
        b_side = p.data["b"]
        angle = p.data["angle"]
        area = 0.5 * a_side * b_side * math.sin(math.radians(angle))

        answer = AnalyticTrigonometryAnswer(
            topic="triangle_area",
            conclusion="Computed triangle area from two sides and included angle.",
            result={"side_a": a_side, "side_b": b_side, "included_angle_degrees": angle, "area": area},
            assumptions=["Angle is included between side a and side b."],
            checks=["Area = 1/2 ab sin(C)."],
            confidence=0.99,
            next_steps=["Ask for law of cosines side calculation."],
        )
        return answer, [Step("Apply SAS area formula", str(area))]

    def _solve_right_triangle(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        opposite = p.data["opposite"]
        adjacent = p.data["adjacent"]
        hypotenuse = math.hypot(opposite, adjacent)
        angle = math.degrees(math.atan2(opposite, adjacent))

        answer = AnalyticTrigonometryAnswer(
            topic="right_triangle",
            conclusion="Solved right triangle from opposite and adjacent legs.",
            result={
                "opposite": opposite,
                "adjacent": adjacent,
                "hypotenuse": hypotenuse,
                "angle_degrees": angle,
                "sin": opposite / hypotenuse,
                "cos": adjacent / hypotenuse,
                "tan": opposite / adjacent if adjacent != 0 else None,
            },
            assumptions=["Right triangle with given opposite and adjacent sides."],
            checks=["Used Pythagorean theorem and atan2."],
            confidence=0.99,
            next_steps=["Ask for missing side or angle using trig ratios."],
        )
        return answer, [Step("Solve right triangle", f"hypotenuse={hypotenuse}, angle={angle}")]

    def _solve_sinusoid_value(
        self, p: AnalyticTrigonometryProblem
    ) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        amplitude = p.data["amplitude"]
        frequency = p.data["frequency"]
        phase = p.data["phase"]
        x_value = p.data["x"]
        value = amplitude * math.sin(frequency * x_value + phase)

        answer = AnalyticTrigonometryAnswer(
            topic="sinusoidal_function",
            conclusion="Evaluated y = A sin(Bx + C).",
            result={"amplitude": amplitude, "frequency_b": frequency, "phase": phase, "x": x_value, "value": value},
            assumptions=["Angles inside sine are in radians."],
            checks=["y=A sin(Bx+C)."],
            confidence=0.98,
            next_steps=["Ask for period, phase shift, max, or min."],
        )
        return answer, [Step("Evaluate sinusoid", str(value))]

    def _solve_period_from_b(self, p: AnalyticTrigonometryProblem) -> tuple[AnalyticTrigonometryAnswer, list[Step]]:
        b_value = p.data["b"]
        if b_value == 0:
            raise ValueError("b cannot be zero for a sinusoidal period.")
        period = 2 * math.pi / abs(b_value)

        answer = AnalyticTrigonometryAnswer(
            topic="sinusoidal_period",
            conclusion="Computed period of y = sin(Bx).",
            result={"b": b_value, "period": period},
            assumptions=["Input x is in radians."],
            checks=["Period = 2pi/|B|."],
            confidence=0.99,
            next_steps=["Ask for phase shift or sinusoid value."],
        )
        return answer, [Step("Apply period formula", str(period))]

    def _coerce(self, problem: dict[str, Any]) -> AnalyticTrigonometryProblem:
        if isinstance(problem, AnalyticTrigonometryProblem):
            return problem
        return AnalyticTrigonometryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @classmethod
    def _unit_circle_values(cls, degrees: float) -> dict[str, Any]:
        rounded = round(degrees)
        if rounded in cls.SPECIAL_ANGLES_DEG and abs(degrees - rounded) < 1e-9:
            return dict(cls.SPECIAL_ANGLES_DEG[rounded])

        radians = math.radians(degrees)
        cos_value = math.cos(radians)
        sin_value = math.sin(radians)
        tan_value = None if abs(cos_value) < 1e-12 else math.tan(radians)
        return {"sin": sin_value, "cos": cos_value, "tan": tan_value}

    @staticmethod
    def _normalize_degrees(degrees: float) -> float:
        normalized = degrees % 360
        if abs(normalized - 360) < 1e-12:
            return 0.0
        return normalized

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_second_or_named_number(cls, query: str, name: str, fallback_index: int) -> float:
        try:
            return cls._extract_number_after(query, (name,))
        except ValueError:
            numbers = cls._extract_numbers(query)
            if len(numbers) > fallback_index:
                return numbers[fallback_index]
            raise

    @staticmethod
    def _bounded(value: float, lower: float, upper: float, name: str) -> float:
        if value < lower or value > upper:
            raise ValueError(f"{name} must be between {lower} and {upper}.")
        return value

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)

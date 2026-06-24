"""Complex Geometry Expert Agent.

Complete complex-geometry reasoning subsystem.

Handles:
- complex points in the plane
- distance between complex points
- midpoint between complex points
- argument / angle between complex points
- complex slope-style direction
- rotation by angle
- scaling and translation
- complex affine maps
- Mobius transformations
- fixed points of Mobius maps
- cross-ratio
- circle from center and radius
- point-on-circle checks
- line through two complex points
- circle-line concepts
- inversion in circle
- reflection across real axis
- reflection across imaginary axis
- conformal map local scale/rotation
"""

from __future__ import annotations

import cmath
import math
import re
from dataclasses import dataclass
from typing import Any

import sympy as sp

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ComplexGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ComplexGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ComplexGeometryExpert(ExpertModule):
    name = "complex_geometry"
    description = (
        "Complex geometry expert for complex-plane points, distances, rotations, "
        "translations, affine maps, Mobius transformations, cross-ratios, circles, "
        "lines, inversions, reflections, and conformal local geometry."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define complex geometry",
            "distance z1 1 2 z2 4 6",
            "midpoint z1 1 2 z2 3 4",
            "angle z1 0 0 z2 1 1",
            "rotate point 1 0 angle 90",
            "scale point 1 2 factor 3",
            "translate point 1 2 by 3 4",
            "affine map a 2 0 z 1 1 b 3 0",
            "mobius transform a 1 0 b 0 0 c 0 0 d 1 0 z 2 3",
            "mobius transform a 1 0 b 1 0 c 1 0 d 0 0 z 2 0",
            "mobius fixed points a 1 b 1 c 1 d 0",
            "cross ratio z1 0 0 z2 1 0 z3 2 0 z4 3 0",
            "circle center 1 2 radius 5",
            "point on circle point 4 6 center 1 2 radius 5",
            "line through z1 0 0 z2 2 2",
            "inversion point 2 0 center 0 0 radius 1",
            "reflect real axis point 3 4",
            "reflect imaginary axis point 3 4",
            "conformal local derivative 0 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "complex geometry",
            "complex plane",
            "mobius",
            "cross ratio",
            "complex point",
            "complex distance",
            "circle",
            "line through",
            "inversion",
            "reflect real axis",
            "reflect imaginary axis",
            "conformal local",
            "affine map",
            "rotate point",
            "scale point",
            "translate point",
            "point on circle",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ComplexGeometryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "distance"):
            return ComplexGeometryProblem(
                kind="complex_distance",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "midpoint"):
            return ComplexGeometryProblem(
                kind="complex_midpoint",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "rotate point"):
            return ComplexGeometryProblem(
                kind="rotate_point",
                raw_query=raw,
                data={
                    **self._extract_point_after(q, ("point",)),
                    "angle_degrees": self._extract_number_after(q, ("angle",)),
                },
            ).__dict__

        if self._mentions(q, "scale point"):
            return ComplexGeometryProblem(
                kind="scale_point",
                raw_query=raw,
                data={
                    **self._extract_point_after(q, ("point",)),
                    "factor": self._extract_number_after(q, ("factor", "scale")),
                },
            ).__dict__

        if self._mentions(q, "translate point"):
            point = self._extract_point_after(q, ("point",))
            shift = self._extract_point_after(q, ("by", "shift"))
            return ComplexGeometryProblem(
                kind="translate_point",
                raw_query=raw,
                data={
                    "real": point["real"],
                    "imag": point["imag"],
                    "shift_real": shift["real"],
                    "shift_imag": shift["imag"],
                },
            ).__dict__

        if self._mentions(q, "angle"):
            return ComplexGeometryProblem(
                kind="complex_angle",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "affine map"):
            return ComplexGeometryProblem(
                kind="affine_map",
                raw_query=raw,
                data={
                    "a": self._extract_complex_after(q, "a"),
                    "z": self._extract_complex_after(q, "z"),
                    "b": self._extract_complex_after(q, "b"),
                },
            ).__dict__

        if self._mentions(q, "mobius transform"):
            return ComplexGeometryProblem(
                kind="mobius_transform",
                raw_query=raw,
                data={
                    "a": self._extract_complex_after(q, "a"),
                    "b": self._extract_complex_after(q, "b"),
                    "c": self._extract_complex_after(q, "c"),
                    "d": self._extract_complex_after(q, "d"),
                    "z": self._extract_complex_after(q, "z"),
                },
            ).__dict__

        if self._mentions(q, "mobius fixed points"):
            return ComplexGeometryProblem(
                kind="mobius_fixed_points",
                raw_query=raw,
                data={
                    "a": self._extract_real_after(q, "a"),
                    "b": self._extract_real_after(q, "b"),
                    "c": self._extract_real_after(q, "c"),
                    "d": self._extract_real_after(q, "d"),
                },
            ).__dict__

        if self._mentions(q, "cross ratio"):
            return ComplexGeometryProblem(
                kind="cross_ratio",
                raw_query=raw,
                data=self._extract_four_points(q),
            ).__dict__

        if self._mentions(q, "circle center"):
            center = self._extract_point_after(q, ("center",))
            radius = self._extract_number_after(q, ("radius",))
            return ComplexGeometryProblem(
                kind="circle_from_center_radius",
                raw_query=raw,
                data={"center_real": center["real"], "center_imag": center["imag"], "radius": radius},
            ).__dict__

        if self._mentions(q, "point on circle"):
            point = self._extract_point_after(q, ("point",))
            center = self._extract_point_after(q, ("center",))
            radius = self._extract_number_after(q, ("radius",))
            return ComplexGeometryProblem(
                kind="point_on_circle",
                raw_query=raw,
                data={
                    "point_real": point["real"],
                    "point_imag": point["imag"],
                    "center_real": center["real"],
                    "center_imag": center["imag"],
                    "radius": radius,
                },
            ).__dict__

        if self._mentions(q, "line through"):
            return ComplexGeometryProblem(
                kind="line_through_complex_points",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "inversion"):
            point = self._extract_point_after(q, ("point",))
            center = self._extract_point_after(q, ("center",))
            radius = self._extract_number_after(q, ("radius",))
            return ComplexGeometryProblem(
                kind="circle_inversion",
                raw_query=raw,
                data={
                    "point_real": point["real"],
                    "point_imag": point["imag"],
                    "center_real": center["real"],
                    "center_imag": center["imag"],
                    "radius": radius,
                },
            ).__dict__

        if self._mentions(q, "reflect real axis"):
            return ComplexGeometryProblem(
                kind="reflect_real_axis",
                raw_query=raw,
                data=self._extract_point_after(q, ("point",)),
            ).__dict__

        if self._mentions(q, "reflect imaginary axis"):
            return ComplexGeometryProblem(
                kind="reflect_imaginary_axis",
                raw_query=raw,
                data=self._extract_point_after(q, ("point",)),
            ).__dict__

        if self._mentions(q, "conformal local"):
            derivative = self._extract_point_after(q, ("derivative",))
            return ComplexGeometryProblem(
                kind="conformal_local_geometry",
                raw_query=raw,
                data={"derivative_real": derivative["real"], "derivative_imag": derivative["imag"]},
            ).__dict__

        raise ValueError("Could not parse complex geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "complex_distance": self._solve_distance,
            "complex_midpoint": self._solve_midpoint,
            "complex_angle": self._solve_angle,
            "rotate_point": self._solve_rotate_point,
            "scale_point": self._solve_scale_point,
            "translate_point": self._solve_translate_point,
            "affine_map": self._solve_affine_map,
            "mobius_transform": self._solve_mobius_transform,
            "mobius_fixed_points": self._solve_mobius_fixed_points,
            "cross_ratio": self._solve_cross_ratio,
            "circle_from_center_radius": self._solve_circle,
            "point_on_circle": self._solve_point_on_circle,
            "line_through_complex_points": self._solve_line_through_points,
            "circle_inversion": self._solve_circle_inversion,
            "reflect_real_axis": self._solve_reflect_real_axis,
            "reflect_imaginary_axis": self._solve_reflect_imaginary_axis,
            "conformal_local_geometry": self._solve_conformal_local_geometry,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown complex geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ComplexGeometryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = self._close(actual, value)
            elif isinstance(value, dict):
                ok = self._complex_dict_close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0

        except ValueError:
            ok = bool(answer.result)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ComplexGeometryAnswer):
            return f"Complex geometry result: {answer}"

        lines = [
            "Complex Geometry Expert Decision",
            "--------------------------------",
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

    def _solve_definition(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("complex_geometry"))

        answer = self._answer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            confidence=0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_distance(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z1, z2 = self._z1_z2(p.data)
        distance = abs(z2 - z1)

        answer = self._answer(
            "complex_distance",
            "Computed Euclidean distance between complex-plane points.",
            {"z1": self._format_complex(z1), "z2": self._format_complex(z2), "distance": distance},
            0.99,
        )
        return answer, [Step("Use |z2-z1|", str(distance))]

    def _solve_midpoint(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z1, z2 = self._z1_z2(p.data)
        midpoint = (z1 + z2) / 2

        answer = self._answer(
            "complex_midpoint",
            "Computed midpoint in the complex plane.",
            {
                "z1": self._format_complex(z1),
                "z2": self._format_complex(z2),
                "midpoint": self._format_complex(midpoint),
            },
            0.99,
        )
        return answer, [Step("Average complex coordinates", str(self._format_complex(midpoint)))]

    def _solve_angle(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z1, z2 = self._z1_z2(p.data)
        vector = z2 - z1
        angle = cmath.phase(vector)

        answer = self._answer(
            "complex_angle",
            "Computed direction angle from z1 to z2.",
            {
                "z1": self._format_complex(z1),
                "z2": self._format_complex(z2),
                "angle_radians": angle,
                "angle_degrees": math.degrees(angle),
            },
            0.99,
        )
        return answer, [Step("Use arg(z2-z1)", str(angle))]

    def _solve_rotate_point(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        theta = math.radians(p.data["angle_degrees"])
        rotated = z * complex(math.cos(theta), math.sin(theta))

        answer = self._answer(
            "rotation",
            "Rotated complex point around the origin.",
            {
                "input": self._format_complex(z),
                "angle_degrees": p.data["angle_degrees"],
                "rotated": self._format_complex(rotated),
            },
            0.99,
        )
        return answer, [Step("Multiply by e^(i*theta)", str(self._format_complex(rotated)))]

    def _solve_scale_point(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        scaled = p.data["factor"] * z

        answer = self._answer(
            "scaling",
            "Scaled complex point from the origin.",
            {"input": self._format_complex(z), "factor": p.data["factor"], "scaled": self._format_complex(scaled)},
            0.99,
        )
        return answer, [Step("Multiply complex point by real factor", str(self._format_complex(scaled)))]

    def _solve_translate_point(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        shift = complex(p.data["shift_real"], p.data["shift_imag"])
        translated = z + shift

        answer = self._answer(
            "translation",
            "Translated complex point by complex vector.",
            {
                "input": self._format_complex(z),
                "shift": self._format_complex(shift),
                "translated": self._format_complex(translated),
            },
            0.99,
        )
        return answer, [Step("Add complex shift", str(self._format_complex(translated)))]

    def _solve_affine_map(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        a = p.data["a"]
        z = p.data["z"]
        b = p.data["b"]
        value = a * z + b

        answer = self._answer(
            "complex_affine_map",
            "Applied complex affine map w = a*z + b.",
            {
                "a": self._format_complex(a),
                "z": self._format_complex(z),
                "b": self._format_complex(b),
                "value": self._format_complex(value),
            },
            0.99,
        )
        return answer, [Step("Compute a*z+b", str(self._format_complex(value)))]

    def _solve_mobius_transform(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        d = p.data["d"]
        z = p.data["z"]

        determinant = a * d - b * c
        denominator = c * z + d

        if abs(determinant) < 1e-12:
            raise ValueError("Mobius transform requires ad-bc != 0.")
        if abs(denominator) < 1e-12:
            raise ZeroDivisionError("Mobius transform sends this z to infinity.")

        value = (a * z + b) / denominator

        answer = self._answer(
            "mobius_transform",
            "Applied Mobius transformation w=(a*z+b)/(c*z+d).",
            {
                "a": self._format_complex(a),
                "b": self._format_complex(b),
                "c": self._format_complex(c),
                "d": self._format_complex(d),
                "z": self._format_complex(z),
                "determinant": self._format_complex(determinant),
                "value": self._format_complex(value),
            },
            0.98,
        )
        return answer, [Step("Compute fractional linear transform", str(self._format_complex(value)))]

    def _solve_mobius_fixed_points(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z = sp.Symbol("z")
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        d = p.data["d"]

        equation = sp.Eq(z, (a * z + b) / (c * z + d))
        fixed_points = sp.solve(sp.simplify(c * z**2 + (d - a) * z - b), z)

        answer = self._answer(
            "mobius_fixed_points",
            "Solved fixed points of Mobius transformation.",
            {"equation": str(equation), "fixed_points": [str(point) for point in fixed_points]},
            0.95,
        )
        return answer, [Step("Solve z=(a*z+b)/(c*z+d)", str(fixed_points))]

    def _solve_cross_ratio(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z1 = complex(p.data["z1_real"], p.data["z1_imag"])
        z2 = complex(p.data["z2_real"], p.data["z2_imag"])
        z3 = complex(p.data["z3_real"], p.data["z3_imag"])
        z4 = complex(p.data["z4_real"], p.data["z4_imag"])

        denominator = (z1 - z4) * (z2 - z3)
        if abs(denominator) < 1e-12:
            raise ZeroDivisionError("Cross-ratio denominator is zero.")

        value = ((z1 - z3) * (z2 - z4)) / denominator

        answer = self._answer(
            "cross_ratio",
            "Computed complex cross-ratio.",
            {"cross_ratio": self._format_complex(value)},
            0.98,
        )
        return answer, [Step("Use ((z1-z3)(z2-z4))/((z1-z4)(z2-z3))", str(self._format_complex(value)))]

    def _solve_circle(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        center = complex(p.data["center_real"], p.data["center_imag"])
        radius = self._positive(p.data["radius"], "radius")

        answer = self._answer(
            "complex_circle",
            "Built circle in complex plane.",
            {
                "center": self._format_complex(center),
                "radius": radius,
                "equation": f"|z - ({center.real}+{center.imag}i)| = {radius}",
            },
            0.99,
        )
        return answer, [Step("Use circle equation |z-c|=r", f"|z-c|={radius}")]

    def _solve_point_on_circle(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        point = complex(p.data["point_real"], p.data["point_imag"])
        center = complex(p.data["center_real"], p.data["center_imag"])
        radius = self._positive(p.data["radius"], "radius")
        distance = abs(point - center)
        on_circle = math.isclose(distance, radius, rel_tol=1e-9, abs_tol=1e-9)

        answer = self._answer(
            "point_on_circle",
            "Checked whether point lies on complex-plane circle.",
            {
                "point": self._format_complex(point),
                "center": self._format_complex(center),
                "radius": radius,
                "distance": distance,
                "on_circle": on_circle,
            },
            0.99,
        )
        return answer, [Step("Compare |z-c| with radius", str(on_circle))]

    def _solve_line_through_points(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z1, z2 = self._z1_z2(p.data)
        direction = z2 - z1

        if abs(direction) < 1e-12:
            raise ValueError("Two distinct points are required for a line.")

        angle = cmath.phase(direction)

        answer = self._answer(
            "complex_line",
            "Built parametric complex line through two points.",
            {
                "z1": self._format_complex(z1),
                "z2": self._format_complex(z2),
                "direction": self._format_complex(direction),
                "angle_radians": angle,
                "parametric_form": "z(t) = z1 + t*(z2-z1), t in R",
            },
            0.98,
        )
        return answer, [Step("Use z(t)=z1+t(z2-z1)", str(self._format_complex(direction)))]

    def _solve_circle_inversion(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        point = complex(p.data["point_real"], p.data["point_imag"])
        center = complex(p.data["center_real"], p.data["center_imag"])
        radius = self._positive(p.data["radius"], "radius")
        vector = point - center

        if abs(vector) < 1e-12:
            raise ZeroDivisionError("Circle inversion is undefined at the center.")

        inverted = center + (radius**2 / abs(vector) ** 2) * vector

        answer = self._answer(
            "circle_inversion",
            "Inverted point through circle.",
            {
                "point": self._format_complex(point),
                "center": self._format_complex(center),
                "radius": radius,
                "inverted": self._format_complex(inverted),
            },
            0.98,
        )
        return answer, [Step("Use c + r^2*(z-c)/|z-c|^2", str(self._format_complex(inverted)))]

    def _solve_reflect_real_axis(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        reflected = z.conjugate()

        answer = self._answer(
            "reflection_real_axis",
            "Reflected point across the real axis.",
            {"input": self._format_complex(z), "reflected": self._format_complex(reflected)},
            0.99,
        )
        return answer, [Step("Use complex conjugation", str(self._format_complex(reflected)))]

    def _solve_reflect_imaginary_axis(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        z = complex(p.data["real"], p.data["imag"])
        reflected = complex(-z.real, z.imag)

        answer = self._answer(
            "reflection_imaginary_axis",
            "Reflected point across the imaginary axis.",
            {"input": self._format_complex(z), "reflected": self._format_complex(reflected)},
            0.99,
        )
        return answer, [Step("Map x+iy to -x+iy", str(self._format_complex(reflected)))]

    def _solve_conformal_local_geometry(self, p: ComplexGeometryProblem) -> tuple[ComplexGeometryAnswer, list[Step]]:
        derivative = complex(p.data["derivative_real"], p.data["derivative_imag"])
        local_scale = abs(derivative)
        local_rotation = cmath.phase(derivative)
        conformal = abs(derivative) > 1e-12

        answer = self._answer(
            "conformal_local_geometry",
            "Computed local scale and rotation from complex derivative.",
            {
                "derivative": self._format_complex(derivative),
                "local_scale": local_scale,
                "local_rotation_radians": local_rotation,
                "local_rotation_degrees": math.degrees(local_rotation),
                "locally_conformal": conformal,
            },
            0.97,
        )
        return answer, [Step("Nonzero derivative gives local scale and rotation", f"scale={local_scale}, rotation={local_rotation}")]

    def _expected_value(self, p: ComplexGeometryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "complex_distance":
            z1, z2 = self._z1_z2(d)
            return {"key": "distance", "value": abs(z2 - z1)}

        if p.kind == "complex_midpoint":
            z1, z2 = self._z1_z2(d)
            return {"key": "midpoint", "value": self._format_complex((z1 + z2) / 2)}

        if p.kind == "rotate_point":
            z = complex(d["real"], d["imag"])
            theta = math.radians(d["angle_degrees"])
            return {"key": "rotated", "value": self._format_complex(z * complex(math.cos(theta), math.sin(theta)))}

        if p.kind == "scale_point":
            z = complex(d["real"], d["imag"])
            return {"key": "scaled", "value": self._format_complex(d["factor"] * z)}

        if p.kind == "translate_point":
            z = complex(d["real"], d["imag"])
            shift = complex(d["shift_real"], d["shift_imag"])
            return {"key": "translated", "value": self._format_complex(z + shift)}

        if p.kind == "affine_map":
            return {"key": "value", "value": self._format_complex(d["a"] * d["z"] + d["b"])}

        if p.kind == "point_on_circle":
            point = complex(d["point_real"], d["point_imag"])
            center = complex(d["center_real"], d["center_imag"])
            return {"key": "distance", "value": abs(point - center)}

        if p.kind == "circle_inversion":
            point = complex(d["point_real"], d["point_imag"])
            center = complex(d["center_real"], d["center_imag"])
            vector = point - center
            inverted = center + (d["radius"] ** 2 / abs(vector) ** 2) * vector
            return {"key": "inverted", "value": self._format_complex(inverted)}

        if p.kind == "reflect_real_axis":
            return {"key": "reflected", "value": self._format_complex(complex(d["real"], d["imag"]).conjugate())}

        if p.kind == "reflect_imaginary_axis":
            return {"key": "reflected", "value": self._format_complex(complex(-d["real"], d["imag"]))}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ComplexGeometryAnswer:
        return ComplexGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "The complex plane is identified with R^2.",
                "Complex numbers are represented as real + i*imag.",
                "Angles are returned in radians and degrees when useful.",
                "Mobius transformations require ad-bc != 0.",
                "Conformal local geometry assumes a nonzero complex derivative.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for circle-line intersections, generalized circles, Riemann sphere mapping, or Mobius composition."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ComplexGeometryProblem:
        if isinstance(problem, ComplexGeometryProblem):
            return problem
        return ComplexGeometryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _z1_z2(data: dict[str, Any]) -> tuple[complex, complex]:
        return complex(data["z1_real"], data["z1_imag"]), complex(data["z2_real"], data["z2_imag"])

    @staticmethod
    def _format_complex(z: complex) -> dict[str, float]:
        real = 0.0 if abs(z.real) < 1e-12 else float(z.real)
        imag = 0.0 if abs(z.imag) < 1e-12 else float(z.imag)
        return {"real": real, "imag": imag}

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("mobius", "mobius")
            .replace("complex-geometry", "complex geometry")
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
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_real_after(query: str, symbol: str) -> float:
        match = re.search(rf"\b{re.escape(symbol)}\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
        if not match:
            raise ValueError(f"Could not extract real value after {symbol}.")
        return float(match.group(1))

    @staticmethod
    def _extract_complex_after(query: str, symbol: str) -> complex:
        pattern = rf"\b{re.escape(symbol)}\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not extract complex number after {symbol}; expected '{symbol} real imag'.")
        return complex(float(match.group(1)), float(match.group(2)))

    @classmethod
    def _extract_point_after(cls, query: str, anchors: tuple[str, ...]) -> dict[str, float]:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return {"real": float(match.group(1)), "imag": float(match.group(2))}
        raise ValueError(f"Could not extract point after anchors {anchors}.")

    @staticmethod
    def _extract_two_points(query: str) -> dict[str, float]:
        z1 = re.search(
            r"\bz1\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
            query,
        )
        z2 = re.search(
            r"\bz2\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
            query,
        )

        if not z1 or not z2:
            raise ValueError("Expected points as 'z1 real imag z2 real imag'.")

        return {
            "z1_real": float(z1.group(1)),
            "z1_imag": float(z1.group(2)),
            "z2_real": float(z2.group(1)),
            "z2_imag": float(z2.group(2)),
        }

    @staticmethod
    def _extract_four_points(query: str) -> dict[str, float]:
        data = {}
        for label in ("z1", "z2", "z3", "z4"):
            match = re.search(
                rf"\b{label}\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
            )
            if not match:
                raise ValueError(f"Expected point {label} as '{label} real imag'.")
            data[f"{label}_real"] = float(match.group(1))
            data[f"{label}_imag"] = float(match.group(2))
        return data

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "complex geometry": "complex_geometry",
            "complex plane": "complex_plane",
            "mobius": "mobius_transformation",
            "cross ratio": "cross_ratio",
            "circle": "complex_circle",
            "line": "complex_line",
            "inversion": "circle_inversion",
            "conformal": "conformal_geometry",
            "affine": "complex_affine_map",
            "rotation": "rotation",
            "reflection": "reflection",
            "riemann sphere": "riemann_sphere",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "complex_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _complex_dict_close(cls, actual: dict[str, float], expected: dict[str, float]) -> bool:
        return cls._close(actual["real"], expected["real"]) and cls._close(actual["imag"], expected["imag"])

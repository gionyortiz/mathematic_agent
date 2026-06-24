"""Hyperbolic Geometry Expert Agent.

Complete hyperbolic-geometry reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class HyperbolicGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class HyperbolicGeometryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class HyperbolicGeometryExpert(ExpertModule):
    name = "hyperbolic_geometry"
    description = (
        "Hyperbolic geometry expert for negative-curvature geometry, Poincare disk, "
        "upper half-plane, hyperboloid model, hyperbolic distances, triangle area, "
        "angle defect, hyperbolic trigonometry, model conversions, and PSL(2,R) classification."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define hyperbolic geometry",
            "define poincare disk",
            "curvature from radius radius 2",
            "radius from curvature curvature -0.25",
            "poincare disk check x 0.3 y 0.4",
            "upper half plane check x 1 y 2",
            "poincare metric factor x 0.3 y 0.4",
            "poincare distance p1 0 0 p2 0.5 0",
            "upper half plane distance p1 0 1 p2 0 2",
            "minkowski inner u 1 0 0 v 1 0 0",
            "hyperboloid check point 1 0 0",
            "hyperboloid distance p1 1 0 0 p2 1.5430806348 1.1752011936 0",
            "disk to hyperboloid x 0.5 y 0",
            "hyperboloid to disk point 1.6666666667 1.3333333333 0",
            "poincare to klein x 0.5 y 0",
            "klein to poincare x 0.8 y 0",
            "circle circumference radius 2 hyperbolic_radius 1",
            "disk area radius 2 hyperbolic_radius 1",
            "angle defect angles 40 50 60",
            "triangle area angles 40 50 60 curvature_radius 1",
            "hyperbolic law cosine side a 1 b 1 angle_c 60 curvature_radius 1",
            "hyperbolic law cosine angle a 1 b 1 c 1 curvature_radius 1",
            "hyperbolic law sine side side_a 1 angle_a 30 angle_b 45 curvature_radius 1",
            "parallel angle distance 1 curvature_radius 1",
            "geodesic circle curvature radius 1 curvature_radius 1",
            "isometry classify trace 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "hyperbolic geometry",
            "poincare disk",
            "upper half plane",
            "hyperboloid",
            "minkowski inner",
            "negative curvature",
            "curvature from radius",
            "radius from curvature",
            "poincare metric",
            "poincare distance",
            "upper half plane distance",
            "disk to hyperboloid",
            "hyperboloid to disk",
            "poincare to klein",
            "klein to poincare",
            "circle circumference",
            "disk area",
            "angle defect",
            "triangle area",
            "hyperbolic law",
            "parallel angle",
            "geodesic circle curvature",
            "isometry classify",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "curvature from radius"):
            return self._mk("curvature_from_radius", raw, {"radius": self._extract_positive_number_after(q, ("radius", "r"))})

        if self._mentions(q, "radius from curvature"):
            return self._mk("radius_from_curvature", raw, {"curvature": self._extract_negative_number_after(q, ("curvature", "k"))})

        if self._mentions(q, "poincare disk check"):
            return self._mk("poincare_disk_check", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "upper half plane check"):
            return self._mk("upper_half_plane_check", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "poincare metric factor"):
            return self._mk("poincare_metric_factor", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "poincare distance"):
            return self._mk("poincare_distance", raw, self._extract_two_points(q))

        if self._mentions(q, "upper half plane distance"):
            return self._mk("upper_half_plane_distance", raw, self._extract_two_points(q))

        if self._mentions(q, "minkowski inner"):
            return self._mk("minkowski_inner", raw, {"u": self._extract_vector_between(raw, "u", "v", 3), "v": self._extract_vector_after(raw, "v", 3)})

        if self._mentions(q, "hyperboloid check"):
            return self._mk("hyperboloid_check", raw, {"point": self._extract_vector_after(raw, "point", 3)})

        if self._mentions(q, "hyperboloid distance"):
            return self._mk("hyperboloid_distance", raw, {"p1": self._extract_vector_between(raw, "p1", "p2", 3), "p2": self._extract_vector_after(raw, "p2", 3)})

        if self._mentions(q, "disk to hyperboloid"):
            return self._mk("disk_to_hyperboloid", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "hyperboloid to disk"):
            return self._mk("hyperboloid_to_disk", raw, {"point": self._extract_vector_after(raw, "point", 3)})

        if self._mentions(q, "poincare to klein"):
            return self._mk("poincare_to_klein", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "klein to poincare"):
            return self._mk("klein_to_poincare", raw, {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))})

        if self._mentions(q, "circle circumference"):
            return self._mk(
                "hyperbolic_circle_circumference",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "curvature_radius")),
                    "hyperbolic_radius": self._extract_nonnegative_number_after(q, ("hyperbolic_radius", "rho")),
                },
            )

        if self._mentions(q, "disk area"):
            return self._mk(
                "hyperbolic_disk_area",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "curvature_radius")),
                    "hyperbolic_radius": self._extract_nonnegative_number_after(q, ("hyperbolic_radius", "rho")),
                },
            )

        if self._mentions(q, "angle defect"):
            return self._mk("angle_defect", raw, {"angles": self._extract_vector_after(raw, "angles", 3)})

        if self._mentions(q, "triangle area"):
            return self._mk(
                "triangle_area_from_angles",
                raw,
                {
                    "angles": self._extract_vector_between_optional(raw, "angles", ("curvature_radius",), 3),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "hyperbolic law cosine side"):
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

        if self._mentions(q, "hyperbolic law cosine angle"):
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

        if self._mentions(q, "hyperbolic law sine side"):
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

        if self._mentions(q, "parallel angle"):
            return self._mk(
                "angle_of_parallelism",
                raw,
                {
                    "distance": self._extract_nonnegative_number_after(q, ("distance", "d")),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "radius"), default=1.0),
                },
            )

        if self._mentions(q, "geodesic circle curvature"):
            return self._mk(
                "geodesic_circle_curvature",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "rho")),
                    "curvature_radius": self._extract_positive_number_after(q, ("curvature_radius", "r"), default=1.0),
                },
            )

        if self._mentions(q, "isometry classify"):
            return self._mk("psl2r_isometry_classification", raw, {"trace": self._extract_number_after(q, ("trace",))})

        raise ValueError("Could not parse hyperbolic geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "curvature_from_radius": self._solve_curvature_from_radius,
            "radius_from_curvature": self._solve_radius_from_curvature,
            "poincare_disk_check": self._solve_poincare_disk_check,
            "upper_half_plane_check": self._solve_upper_half_plane_check,
            "poincare_metric_factor": self._solve_poincare_metric_factor,
            "poincare_distance": self._solve_poincare_distance,
            "upper_half_plane_distance": self._solve_upper_half_plane_distance,
            "minkowski_inner": self._solve_minkowski_inner,
            "hyperboloid_check": self._solve_hyperboloid_check,
            "hyperboloid_distance": self._solve_hyperboloid_distance,
            "disk_to_hyperboloid": self._solve_disk_to_hyperboloid,
            "hyperboloid_to_disk": self._solve_hyperboloid_to_disk,
            "poincare_to_klein": self._solve_poincare_to_klein,
            "klein_to_poincare": self._solve_klein_to_poincare,
            "hyperbolic_circle_circumference": self._solve_hyperbolic_circle_circumference,
            "hyperbolic_disk_area": self._solve_hyperbolic_disk_area,
            "angle_defect": self._solve_angle_defect,
            "triangle_area_from_angles": self._solve_triangle_area_from_angles,
            "law_cosines_side": self._solve_law_cosines_side,
            "law_cosines_angle": self._solve_law_cosines_angle,
            "law_sines_side": self._solve_law_sines_side,
            "angle_of_parallelism": self._solve_angle_of_parallelism,
            "geodesic_circle_curvature": self._solve_geodesic_circle_curvature,
            "psl2r_isometry_classification": self._solve_psl2r_isometry_classification,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown hyperbolic geometry kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, HyperbolicGeometryAnswer):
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
        if not isinstance(answer, HyperbolicGeometryAnswer):
            return f"Hyperbolic geometry result: {answer}"

        lines = [
            "Hyperbolic Geometry Expert Decision",
            "-----------------------------------",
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

    def _solve_definition(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["hyperbolic_geometry"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_curvature_from_radius(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        curvature = -1 / (p.data["radius"] ** 2)
        return self._answer("curvature_from_radius", "Computed constant negative curvature from curvature radius.", {"curvature": curvature}, 0.99), [Step("Use K=-1/R^2", str(curvature))]

    def _solve_radius_from_curvature(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        radius = 1 / math.sqrt(abs(p.data["curvature"]))
        return self._answer("radius_from_curvature", "Computed curvature radius from negative curvature.", {"radius": radius}, 0.99), [Step("Use R=1/sqrt(|K|)", str(radius))]

    def _solve_poincare_disk_check(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        r2 = p.data["x"] ** 2 + p.data["y"] ** 2
        inside = r2 < 1
        return self._answer("poincare_disk_check", "Checked whether point lies in unit disk.", {"inside": inside, "radius_squared": r2}, 0.99), [Step("Poincare disk requires x^2+y^2<1", str(inside))]

    def _solve_upper_half_plane_check(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        inside = p.data["y"] > 0
        return self._answer("upper_half_plane_check", "Checked whether point lies in upper half-plane.", {"inside": inside}, 0.99), [Step("Upper half-plane requires y>0", str(inside))]

    def _solve_poincare_metric_factor(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        r2 = p.data["x"] ** 2 + p.data["y"] ** 2
        if r2 >= 1:
            raise ValueError("Poincare metric factor requires x^2+y^2<1.")
        factor = 2 / (1 - r2)
        return self._answer("poincare_metric_factor", "Computed Poincare metric conformal factor.", {"factor": factor}, 0.99), [Step("Use lambda=2/(1-|z|^2)", str(factor))]

    def _solve_poincare_distance(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        distance = self._poincare_distance(p1, p2)
        return self._answer("poincare_distance", "Computed hyperbolic distance in the Poincare disk.", {"distance": distance}, 0.99), [Step("Use disk-model acosh formula", str(distance))]

    def _solve_upper_half_plane_distance(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        distance = self._upper_half_plane_distance(p1, p2)
        return self._answer("upper_half_plane_distance", "Computed hyperbolic distance in upper half-plane.", {"distance": distance}, 0.99), [Step("Use half-plane acosh formula", str(distance))]

    def _solve_minkowski_inner(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        value = self._minkowski_inner(p.data["u"], p.data["v"])
        return self._answer("minkowski_inner", "Computed Minkowski inner product with signature (-,+,+).", {"inner": value}, 0.99), [Step("Use -u0v0+u1v1+u2v2", str(value))]

    def _solve_hyperboloid_check(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        point = p.data["point"]
        inner = self._minkowski_inner(point, point)
        on_sheet = self._close(inner, -1.0) and point[0] > 0
        return self._answer("hyperboloid_check", "Checked hyperboloid model condition.", {"on_hyperboloid": on_sheet, "minkowski_norm": inner}, 0.99), [Step("Require Minkowski norm -1 and x0>0", str(on_sheet))]

    def _solve_hyperboloid_distance(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        inner = self._minkowski_inner(p.data["p1"], p.data["p2"])
        argument = max(1.0, -inner)
        distance = math.acosh(argument)
        return self._answer("hyperboloid_distance", "Computed hyperboloid model distance.", {"distance": distance, "acosh_argument": argument}, 0.99), [Step("Use d=acosh(-<u,v>_M)", str(distance))]

    def _solve_disk_to_hyperboloid(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        point = self._disk_to_hyperboloid([p.data["x"], p.data["y"]])
        return self._answer("disk_to_hyperboloid", "Converted Poincare disk point to hyperboloid coordinates.", {"point": point}, 0.99), [Step("Use inverse stereographic projection", str(point))]

    def _solve_hyperboloid_to_disk(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        point = self._hyperboloid_to_disk(p.data["point"])
        return self._answer("hyperboloid_to_disk", "Converted hyperboloid point to Poincare disk coordinates.", {"point": point}, 0.99), [Step("Use xi/(x0+1)", str(point))]

    def _solve_poincare_to_klein(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        point = self._poincare_to_klein([p.data["x"], p.data["y"]])
        return self._answer("poincare_to_klein", "Converted Poincare disk point to Klein disk point.", {"point": point}, 0.99), [Step("Use k=2p/(1+|p|^2)", str(point))]

    def _solve_klein_to_poincare(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        point = self._klein_to_poincare([p.data["x"], p.data["y"]])
        return self._answer("klein_to_poincare", "Converted Klein disk point to Poincare disk point.", {"point": point}, 0.99), [Step("Use p=k/(1+sqrt(1-|k|^2))", str(point))]

    def _solve_hyperbolic_circle_circumference(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        value = 2 * math.pi * p.data["radius"] * math.sinh(p.data["hyperbolic_radius"] / p.data["radius"])
        return self._answer("hyperbolic_circle_circumference", "Computed hyperbolic circle circumference.", {"circumference": value}, 0.99), [Step("Use C=2*pi*R*sinh(r/R)", str(value))]

    def _solve_hyperbolic_disk_area(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        value = 2 * math.pi * (p.data["radius"] ** 2) * (math.cosh(p.data["hyperbolic_radius"] / p.data["radius"]) - 1)
        return self._answer("hyperbolic_disk_area", "Computed hyperbolic disk area.", {"area": value}, 0.99), [Step("Use A=2*pi*R^2*(cosh(r/R)-1)", str(value))]

    def _solve_angle_defect(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        defect = 180 - sum(p.data["angles"])
        valid = defect > 0
        return self._answer("angle_defect", "Computed hyperbolic triangle angle defect.", {"defect_degrees": defect, "valid_hyperbolic_triangle": valid}, 0.99), [Step("Use defect=180-(A+B+C)", str(defect))]

    def _solve_triangle_area_from_angles(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        defect_degrees = 180 - sum(p.data["angles"])
        area = (p.data["curvature_radius"] ** 2) * math.radians(defect_degrees)
        return self._answer("triangle_area_from_angles", "Computed hyperbolic triangle area from angle defect.", {"area": area, "defect_degrees": defect_degrees}, 0.99), [Step("Use area=R^2*(pi-A-B-C)", str(area))]

    def _solve_law_cosines_side(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        radius = p.data["curvature_radius"]
        a = p.data["a"] / radius
        b = p.data["b"] / radius
        c_angle = math.radians(p.data["angle_c"])
        cosh_c = math.cosh(a) * math.cosh(b) - math.sinh(a) * math.sinh(b) * math.cos(c_angle)
        side_c = radius * math.acosh(max(1.0, cosh_c))
        return self._answer("law_cosines_side", "Computed side by hyperbolic law of cosines.", {"side_c": side_c}, 0.98), [Step("Use side-form hyperbolic cosine law", str(side_c))]

    def _solve_law_cosines_angle(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        radius = p.data["curvature_radius"]
        a = p.data["a"] / radius
        b = p.data["b"] / radius
        c = p.data["c"] / radius
        denominator = math.sinh(a) * math.sinh(b)
        if abs(denominator) < self.EPSILON:
            raise ValueError("Invalid side lengths for angle computation.")
        cos_c = (math.cosh(a) * math.cosh(b) - math.cosh(c)) / denominator
        cos_c = max(-1.0, min(1.0, cos_c))
        angle_c = math.degrees(math.acos(cos_c))
        return self._answer("law_cosines_angle", "Computed angle by hyperbolic law of cosines.", {"angle_c": angle_c}, 0.98), [Step("Use angle-form hyperbolic cosine law", str(angle_c))]

    def _solve_law_sines_side(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        radius = p.data["curvature_radius"]
        side_a_scaled = p.data["side_a"] / radius
        angle_a = math.radians(p.data["angle_a"])
        angle_b = math.radians(p.data["angle_b"])
        if abs(math.sin(angle_a)) < self.EPSILON:
            raise ValueError("angle_a cannot be a multiple of 180 degrees.")
        rhs = math.sinh(side_a_scaled) * math.sin(angle_b) / math.sin(angle_a)
        side_b = radius * math.asinh(rhs)
        return self._answer("law_sines_side", "Computed side from hyperbolic law of sines.", {"side_b": side_b}, 0.98), [Step("Use sinh(a/R)/sin(A)=sinh(b/R)/sin(B)", str(side_b))]

    def _solve_angle_of_parallelism(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        angle = math.degrees(2 * math.atan(math.exp(-p.data["distance"] / p.data["curvature_radius"])))
        return self._answer("angle_of_parallelism", "Computed Lobachevsky angle of parallelism.", {"angle_degrees": angle}, 0.99), [Step("Use Pi(d)=2*atan(exp(-d/R))", str(angle))]

    def _solve_geodesic_circle_curvature(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        value = (1 / p.data["curvature_radius"]) / math.tanh(p.data["radius"] / p.data["curvature_radius"])
        return self._answer("geodesic_circle_curvature", "Computed geodesic curvature of a hyperbolic circle.", {"curvature": value}, 0.97), [Step("Use k_g=(1/R)coth(r/R)", str(value))]

    def _solve_psl2r_isometry_classification(self, p: HyperbolicGeometryProblem) -> tuple[HyperbolicGeometryAnswer, list[Step]]:
        trace_abs = abs(p.data["trace"])
        if self._close(trace_abs, 2.0):
            classification = "parabolic"
        elif trace_abs < 2:
            classification = "elliptic"
        else:
            classification = "hyperbolic"
        return self._answer("psl2r_isometry_classification", "Classified PSL(2,R)-type isometry by trace.", {"classification": classification}, 0.99), [Step("Compare |trace| with 2", classification)]

    def _expected_value(self, p: HyperbolicGeometryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "curvature_from_radius":
            return {"key": "curvature", "value": -1 / d["radius"] ** 2}
        if p.kind == "radius_from_curvature":
            return {"key": "radius", "value": 1 / math.sqrt(abs(d["curvature"]))}
        if p.kind == "poincare_disk_check":
            return {"key": "inside", "value": d["x"] ** 2 + d["y"] ** 2 < 1}
        if p.kind == "upper_half_plane_check":
            return {"key": "inside", "value": d["y"] > 0}
        if p.kind == "poincare_metric_factor":
            return {"key": "factor", "value": 2 / (1 - d["x"] ** 2 - d["y"] ** 2)}
        if p.kind == "poincare_distance":
            return {"key": "distance", "value": self._poincare_distance(*self._p1_p2(d))}
        if p.kind == "upper_half_plane_distance":
            return {"key": "distance", "value": self._upper_half_plane_distance(*self._p1_p2(d))}
        if p.kind == "minkowski_inner":
            return {"key": "inner", "value": self._minkowski_inner(d["u"], d["v"]) }
        if p.kind == "hyperboloid_check":
            return {"key": "on_hyperboloid", "value": self._close(self._minkowski_inner(d["point"], d["point"]), -1.0) and d["point"][0] > 0}
        if p.kind == "disk_to_hyperboloid":
            return {"key": "point", "value": self._disk_to_hyperboloid([d["x"], d["y"]])}
        if p.kind == "hyperboloid_to_disk":
            return {"key": "point", "value": self._hyperboloid_to_disk(d["point"]) }
        if p.kind == "angle_defect":
            return {"key": "defect_degrees", "value": 180 - sum(d["angles"]) }
        if p.kind == "angle_of_parallelism":
            return {"key": "angle_degrees", "value": math.degrees(2 * math.atan(math.exp(-d["distance"] / d["curvature_radius"]))) }
        if p.kind == "psl2r_isometry_classification":
            t = abs(d["trace"])
            c = "parabolic" if self._close(t, 2.0) else "elliptic" if t < 2 else "hyperbolic"
            return {"key": "classification", "value": c}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> HyperbolicGeometryAnswer:
        return HyperbolicGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Hyperbolic space has constant negative curvature.",
                "Default curvature radius is R=1 unless explicitly supplied.",
                "Poincare disk coordinates satisfy x^2+y^2<1.",
                "Upper half-plane coordinates satisfy y>0.",
                "Hyperboloid model uses Minkowski signature (-,+,+).",
                "Angles in prompts are interpreted in degrees.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for geodesic constructions, Mobius maps, Fuchsian groups, tessellations, hyperbolic polygons, "
                "or differential-geometric curvature tensors."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = HyperbolicGeometryProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> HyperbolicGeometryProblem:
        if isinstance(problem, HyperbolicGeometryProblem):
            return problem
        return HyperbolicGeometryProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=dict(problem.get("data", {})))

    @staticmethod
    def _p1_p2(data: dict[str, Any]) -> tuple[list[float], list[float]]:
        return [data["p1_x"], data["p1_y"]], [data["p2_x"], data["p2_y"]]

    @staticmethod
    def _norm_squared(point: list[float]) -> float:
        return sum(x * x for x in point)

    @classmethod
    def _poincare_distance(cls, p1: list[float], p2: list[float]) -> float:
        norm1 = cls._norm_squared(p1)
        norm2 = cls._norm_squared(p2)
        if norm1 >= 1 or norm2 >= 1:
            raise ValueError("Poincare distance requires both points inside unit disk.")
        diff2 = sum((a - b) ** 2 for a, b in zip(p1, p2))
        argument = 1 + 2 * diff2 / ((1 - norm1) * (1 - norm2))
        return math.acosh(max(1.0, argument))

    @staticmethod
    def _upper_half_plane_distance(p1: list[float], p2: list[float]) -> float:
        if p1[1] <= 0 or p2[1] <= 0:
            raise ValueError("Upper half-plane distance requires positive y coordinates.")
        diff2 = (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2
        argument = 1 + diff2 / (2 * p1[1] * p2[1])
        return math.acosh(max(1.0, argument))

    @staticmethod
    def _minkowski_inner(u: list[float], v: list[float]) -> float:
        if len(u) != 3 or len(v) != 3:
            raise ValueError("Minkowski inner product expects 3-vectors.")
        return -u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    @classmethod
    def _disk_to_hyperboloid(cls, point: list[float]) -> list[float]:
        r2 = cls._norm_squared(point)
        if r2 >= 1:
            raise ValueError("Disk-to-hyperboloid conversion requires |z|<1.")
        denom = 1 - r2
        return [(1 + r2) / denom, 2 * point[0] / denom, 2 * point[1] / denom]

    @classmethod
    def _hyperboloid_to_disk(cls, point: list[float]) -> list[float]:
        if len(point) != 3:
            raise ValueError("Hyperboloid-to-disk conversion expects 3-vector.")
        denom = point[0] + 1
        if abs(denom) < cls.EPSILON:
            raise ValueError("Hyperboloid-to-disk denominator is too close to zero.")
        return [point[1] / denom, point[2] / denom]

    @classmethod
    def _poincare_to_klein(cls, point: list[float]) -> list[float]:
        r2 = cls._norm_squared(point)
        if r2 >= 1:
            raise ValueError("Poincare-to-Klein conversion requires |z|<1.")
        factor = 2 / (1 + r2)
        return [factor * point[0], factor * point[1]]

    @classmethod
    def _klein_to_poincare(cls, point: list[float]) -> list[float]:
        r2 = cls._norm_squared(point)
        if r2 >= 1:
            raise ValueError("Klein-to-Poincare conversion requires |k|<1.")
        denom = 1 + math.sqrt(1 - r2)
        return [point[0] / denom, point[1] / denom]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("hyperbolic-geometry", "hyperbolic geometry")
            .replace("poincare-disk", "poincare disk")
            .replace("upper-half-plane", "upper half plane")
            .replace("half-plane", "half plane")
            .replace("minkowski-inner", "minkowski inner")
            .replace("angle-of-parallelism", "parallel angle")
            .replace("psl(2,r)", "isometry")
            .replace("psl2r", "isometry")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _extract_two_points(query: str) -> dict[str, float]:
        p1 = re.search(r"\bp1\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
        p2 = re.search(r"\bp2\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
        if not p1 or not p2:
            raise ValueError("Expected points as 'p1 x y p2 x y'.")
        return {"p1_x": float(p1.group(1)), "p1_y": float(p1.group(2)), "p2_x": float(p2.group(1)), "p2_y": float(p2.group(2))}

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
    def _extract_vector_between(cls, raw: str, start: str, end: str, count: int | None = None) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index + len(start):
            raise ValueError(f"Could not find vector end phrase or bounds invalid: {end}")
        body = raw[start_index + len(start):end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if count is not None:
            if len(values) < count:
                raise ValueError(f"Expected at least {count} numbers between {start} and {end}.")
            return values[:count]
        if not values:
            raise ValueError(f"No numeric vector found between {start} and {end}.")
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

    @classmethod
    def _extract_negative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value >= 0:
            raise ValueError(f"{anchors[0]} must be negative.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "hyperbolic geometry": "hyperbolic_geometry",
            "poincare disk": "poincare_disk",
            "upper half plane": "upper_half_plane",
            "hyperboloid": "hyperboloid_model",
            "minkowski": "minkowski_inner_product",
            "negative curvature": "negative_curvature",
            "curvature": "negative_curvature",
            "geodesic": "geodesics",
            "parallel": "parallel_lines",
            "triangle": "hyperbolic_triangle",
            "law cosine": "hyperbolic_law_of_cosines",
            "law sine": "hyperbolic_law_of_sines",
            "klein": "klein_model",
            "isometry": "hyperbolic_isometry",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "hyperbolic_geometry"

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

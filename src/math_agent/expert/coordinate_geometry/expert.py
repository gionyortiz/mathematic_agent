"""Coordinate Geometry Expert Agent.

Complete coordinate-geometry reasoning subsystem.

Handles:
- points in 2D
- distance formula
- midpoint formula
- slope
- line equation
- point-slope form
- slope-intercept form
- parallel/perpendicular line checks
- intersection of two lines
- distance from point to line
- circle equation
- point-on-circle checks
- circle diameter equation
- parabola basics
- ellipse basics
- hyperbola basics
- coordinate translation
- coordinate scaling
- coordinate rotation around origin
- polygon area by coordinates
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CoordinateGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CoordinateGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CoordinateGeometryExpert(ExpertModule):
    name = "coordinate_geometry"
    description = (
        "Coordinate geometry expert for points, distances, midpoints, slopes, line equations, "
        "line intersections, parallel/perpendicular tests, point-line distance, circles, conics, "
        "coordinate transforms, and polygon area in the coordinate plane."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define coordinate geometry",
            "distance p1 0 0 p2 3 4",
            "midpoint p1 0 0 p2 4 6",
            "slope p1 1 2 p2 3 6",
            "line through p1 0 1 p2 2 5",
            "point slope line point 2 3 slope 4",
            "slope intercept slope 2 intercept 3",
            "parallel slopes m1 2 m2 2",
            "perpendicular slopes m1 2 m2 -0.5",
            "line intersection line1 a 1 b -1 c 0 line2 a 1 b 1 c -4",
            "point line distance point 1 0 line a 1 b -1 c 0",
            "circle equation center 1 2 radius 5",
            "point on circle point 4 6 center 1 2 radius 5",
            "circle from diameter p1 0 0 p2 4 0",
            "parabola vertex h 1 k 2 p 3 orientation vertical",
            "ellipse equation center 0 0 a 5 b 3",
            "hyperbola equation center 0 0 a 5 b 3 orientation horizontal",
            "translate point 1 2 dx 3 dy 4",
            "scale point 1 2 sx 3 sy 4",
            "rotate point 1 0 angle 90",
            "polygon area points 0 0;4 0;4 3;0 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "coordinate geometry",
            "distance",
            "midpoint",
            "slope",
            "line through",
            "point slope line",
            "slope intercept",
            "parallel slopes",
            "perpendicular slopes",
            "line intersection",
            "point line distance",
            "circle equation",
            "point on circle",
            "circle from diameter",
            "parabola",
            "ellipse",
            "hyperbola",
            "translate point",
            "scale point",
            "rotate point",
            "polygon area",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CoordinateGeometryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "line intersection"):
            return CoordinateGeometryProblem(
                kind="line_intersection",
                raw_query=raw,
                data={
                    "line1": self._extract_line_coefficients(q, "line1"),
                    "line2": self._extract_line_coefficients(q, "line2"),
                },
            ).__dict__

        if self._mentions(q, "point line distance"):
            return CoordinateGeometryProblem(
                kind="point_line_distance",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "line": self._extract_line_coefficients(q, "line"),
                },
            ).__dict__

        if self._mentions(q, "circle equation"):
            return CoordinateGeometryProblem(
                kind="circle_equation",
                raw_query=raw,
                data={
                    "center": self._extract_named_point(q, "center"),
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                },
            ).__dict__

        if self._mentions(q, "point on circle"):
            return CoordinateGeometryProblem(
                kind="point_on_circle",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "center": self._extract_named_point(q, "center"),
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                },
            ).__dict__

        if self._mentions(q, "circle from diameter"):
            return CoordinateGeometryProblem(
                kind="circle_from_diameter",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "line through"):
            return CoordinateGeometryProblem(
                kind="line_through_two_points",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "point slope line"):
            return CoordinateGeometryProblem(
                kind="point_slope_line",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "slope": self._extract_number_after(q, ("slope", "m")),
                },
            ).__dict__

        if self._mentions(q, "slope intercept"):
            return CoordinateGeometryProblem(
                kind="slope_intercept_line",
                raw_query=raw,
                data={
                    "slope": self._extract_number_after(q, ("slope", "m")),
                    "intercept": self._extract_number_after(q, ("intercept", "b")),
                },
            ).__dict__

        if self._mentions(q, "parallel slopes"):
            return CoordinateGeometryProblem(
                kind="parallel_slopes",
                raw_query=raw,
                data={
                    "m1": self._extract_number_after(q, ("m1",)),
                    "m2": self._extract_number_after(q, ("m2",)),
                },
            ).__dict__

        if self._mentions(q, "perpendicular slopes"):
            return CoordinateGeometryProblem(
                kind="perpendicular_slopes",
                raw_query=raw,
                data={
                    "m1": self._extract_number_after(q, ("m1",)),
                    "m2": self._extract_number_after(q, ("m2",)),
                },
            ).__dict__

        if self._mentions(q, "parabola"):
            return CoordinateGeometryProblem(
                kind="parabola_equation",
                raw_query=raw,
                data={
                    "h": self._extract_number_after(q, ("h",)),
                    "k": self._extract_number_after(q, ("k",)),
                    "p": self._extract_nonzero_number_after(q, ("p",)),
                    "orientation": self._extract_word_after(q, "orientation", default="vertical"),
                },
            ).__dict__

        if self._mentions(q, "ellipse"):
            return CoordinateGeometryProblem(
                kind="ellipse_equation",
                raw_query=raw,
                data={
                    "center": self._extract_named_point(q, "center"),
                    "a": self._extract_positive_number_after(q, ("a",)),
                    "b": self._extract_positive_number_after(q, ("b",)),
                },
            ).__dict__

        if self._mentions(q, "hyperbola"):
            return CoordinateGeometryProblem(
                kind="hyperbola_equation",
                raw_query=raw,
                data={
                    "center": self._extract_named_point(q, "center"),
                    "a": self._extract_positive_number_after(q, ("a",)),
                    "b": self._extract_positive_number_after(q, ("b",)),
                    "orientation": self._extract_word_after(q, "orientation", default="horizontal"),
                },
            ).__dict__

        if self._mentions(q, "translate point"):
            return CoordinateGeometryProblem(
                kind="translate_point",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "dx": self._extract_number_after(q, ("dx",)),
                    "dy": self._extract_number_after(q, ("dy",)),
                },
            ).__dict__

        if self._mentions(q, "scale point"):
            return CoordinateGeometryProblem(
                kind="scale_point",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "sx": self._extract_number_after(q, ("sx",)),
                    "sy": self._extract_number_after(q, ("sy",)),
                },
            ).__dict__

        if self._mentions(q, "rotate point"):
            return CoordinateGeometryProblem(
                kind="rotate_point",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "angle": self._extract_number_after(q, ("angle",)),
                },
            ).__dict__

        if self._mentions(q, "polygon area"):
            return CoordinateGeometryProblem(
                kind="polygon_area",
                raw_query=raw,
                data={"points": self._extract_point_list_after(raw, "points")},
            ).__dict__

        if self._mentions(q, "midpoint"):
            return CoordinateGeometryProblem(kind="midpoint", raw_query=raw, data=self._extract_two_points(q)).__dict__

        if self._mentions(q, "distance"):
            return CoordinateGeometryProblem(kind="distance", raw_query=raw, data=self._extract_two_points(q)).__dict__

        if self._mentions(q, "slope"):
            return CoordinateGeometryProblem(kind="slope", raw_query=raw, data=self._extract_two_points(q)).__dict__

        raise ValueError("Could not parse coordinate geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "distance": self._solve_distance,
            "midpoint": self._solve_midpoint,
            "slope": self._solve_slope,
            "line_through_two_points": self._solve_line_through_two_points,
            "point_slope_line": self._solve_point_slope_line,
            "slope_intercept_line": self._solve_slope_intercept_line,
            "parallel_slopes": self._solve_parallel_slopes,
            "perpendicular_slopes": self._solve_perpendicular_slopes,
            "line_intersection": self._solve_line_intersection,
            "point_line_distance": self._solve_point_line_distance,
            "circle_equation": self._solve_circle_equation,
            "point_on_circle": self._solve_point_on_circle,
            "circle_from_diameter": self._solve_circle_from_diameter,
            "parabola_equation": self._solve_parabola_equation,
            "ellipse_equation": self._solve_ellipse_equation,
            "hyperbola_equation": self._solve_hyperbola_equation,
            "translate_point": self._solve_translate_point,
            "scale_point": self._solve_scale_point,
            "rotate_point": self._solve_rotate_point,
            "polygon_area": self._solve_polygon_area,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown coordinate geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CoordinateGeometryAnswer):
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
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CoordinateGeometryAnswer):
            return f"Coordinate geometry result: {answer}"

        lines = [
            "Coordinate Geometry Expert Decision",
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
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("coordinate_geometry"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_distance(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        distance = self._distance(p1, p2)
        answer = self._answer("distance", "Computed distance between two coordinate points.", {"distance": distance}, 0.99)
        return answer, [Step("Use distance formula", str(distance))]

    def _solve_midpoint(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        midpoint = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]
        answer = self._answer("midpoint", "Computed midpoint between two coordinate points.", {"midpoint": midpoint}, 0.99)
        return answer, [Step("Average x-coordinates and y-coordinates", str(midpoint))]

    def _solve_slope(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        dx = p2[0] - p1[0]
        if abs(dx) <= self.EPSILON:
            raise ValueError("Slope is undefined for vertical line segments.")
        slope = (p2[1] - p1[1]) / dx
        answer = self._answer("slope", "Computed slope between two points.", {"slope": slope}, 0.99)
        return answer, [Step("Use (y2-y1)/(x2-x1)", str(slope))]

    def _solve_line_through_two_points(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        a, b, c = self._line_coefficients_from_points(p1, p2)
        equation = f"{a}x + {b}y + {c} = 0"
        answer = self._answer(
            "line_through_two_points",
            "Computed standard-form line through two points.",
            {"a": a, "b": b, "c": c, "equation": equation},
            0.99,
        )
        return answer, [Step("Build standard-form line ax+by+c=0", equation)]

    def _solve_point_slope_line(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        x0, y0 = p.data["point"]
        slope = p.data["slope"]
        a = -slope
        b = 1.0
        c = slope * x0 - y0
        form = f"y - {float(y0)} = {float(slope)}(x - {float(x0)})"
        answer = self._answer(
            "point_slope_line",
            "Built line from point-slope form.",
            {"a": a, "b": b, "c": c, "point_slope_form": form},
            0.99,
        )
        return answer, [Step("Use y-y0=m(x-x0)", form)]

    def _solve_slope_intercept_line(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        slope = p.data["slope"]
        intercept = p.data["intercept"]
        equation = f"y = {float(slope)}x + {float(intercept)}"
        answer = self._answer(
            "slope_intercept_line",
            "Built slope-intercept line y=mx+b.",
            {"slope": slope, "intercept": intercept, "equation": equation},
            0.99,
        )
        return answer, [Step("Use y=mx+b", equation)]

    def _solve_parallel_slopes(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        parallel = self._close(p.data["m1"], p.data["m2"])
        answer = self._answer("parallel_slopes", "Checked whether slopes are parallel.", {"parallel": parallel}, 0.99)
        return answer, [Step("Parallel nonvertical lines have equal slopes", str(parallel))]

    def _solve_perpendicular_slopes(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        perpendicular = self._close(p.data["m1"] * p.data["m2"], -1.0)
        answer = self._answer(
            "perpendicular_slopes",
            "Checked whether slopes are perpendicular.",
            {"perpendicular": perpendicular},
            0.99,
        )
        return answer, [Step("Perpendicular slopes multiply to -1", str(perpendicular))]

    def _solve_line_intersection(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        a1, b1, c1 = p.data["line1"]
        a2, b2, c2 = p.data["line2"]
        determinant = a1 * b2 - a2 * b1

        if abs(determinant) <= self.EPSILON:
            answer = self._answer(
                "line_intersection",
                "Lines are parallel or coincident; no unique intersection.",
                {"has_unique_intersection": False},
                0.99,
            )
            return answer, [Step("Determinant is zero", str(determinant))]

        x = (b1 * c2 - b2 * c1) / determinant
        y = (c1 * a2 - c2 * a1) / determinant
        point = [x, y]

        answer = self._answer(
            "line_intersection",
            "Computed unique intersection point of two lines.",
            {"has_unique_intersection": True, "intersection": point},
            0.99,
        )
        return answer, [Step("Solve linear system by Cramer-style formulas", str(point))]

    def _solve_point_line_distance(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        x0, y0 = p.data["point"]
        a, b, c = p.data["line"]
        denominator = math.sqrt(a * a + b * b)
        if denominator <= self.EPSILON:
            raise ValueError("Line coefficients a and b cannot both be zero.")
        distance = abs(a * x0 + b * y0 + c) / denominator
        answer = self._answer("point_line_distance", "Computed distance from point to line.", {"distance": distance}, 0.99)
        return answer, [Step("Use |ax0+by0+c|/sqrt(a^2+b^2)", str(distance))]

    def _solve_circle_equation(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        h, k = p.data["center"]
        r = p.data["radius"]
        equation = f"(x - {float(h)})^2 + (y - {float(k)})^2 = {float(r**2)}"
        answer = self._answer(
            "circle_equation",
            "Built circle equation from center and radius.",
            {"equation": equation, "center": [h, k], "radius": r},
            0.99,
        )
        return answer, [Step("Use (x-h)^2+(y-k)^2=r^2", equation)]

    def _solve_point_on_circle(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        distance = self._distance(p.data["point"], p.data["center"])
        on_circle = self._close(distance, p.data["radius"])
        answer = self._answer(
            "point_on_circle",
            "Checked whether point lies on circle.",
            {"distance": distance, "on_circle": on_circle},
            0.99,
        )
        return answer, [Step("Compare distance to radius", str(on_circle))]

    def _solve_circle_from_diameter(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        center = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]
        radius = self._distance(p1, p2) / 2
        h, k = center
        equation = f"(x - {h})^2 + (y - {k})^2 = {radius**2}"
        answer = self._answer(
            "circle_from_diameter",
            "Built circle from diameter endpoints.",
            {"center": center, "radius": radius, "equation": equation},
            0.99,
        )
        return answer, [Step("Center is midpoint; radius is half distance", equation)]

    def _solve_parabola_equation(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        h = p.data["h"]
        k = p.data["k"]
        focal = p.data["p"]
        orientation = p.data["orientation"]

        if orientation.startswith("v"):
            equation = f"(x - {h})^2 = {4 * focal}(y - {k})"
            focus = [h, k + focal]
            directrix = f"y = {k - focal}"
        else:
            equation = f"(y - {k})^2 = {4 * focal}(x - {h})"
            focus = [h + focal, k]
            directrix = f"x = {h - focal}"

        answer = self._answer(
            "parabola_equation",
            "Built standard parabola equation from vertex and focal parameter.",
            {"equation": equation, "focus": focus, "directrix": directrix},
            0.98,
        )
        return answer, [Step("Use standard parabola equation", equation)]

    def _solve_ellipse_equation(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        h, k = p.data["center"]
        a = p.data["a"]
        b = p.data["b"]
        equation = f"(x - {float(h)})^2/{float(a**2)} + (y - {float(k)})^2/{float(b**2)} = 1"
        answer = self._answer("ellipse_equation", "Built standard axis-aligned ellipse equation.", {"equation": equation}, 0.98)
        return answer, [Step("Use axis-aligned ellipse standard form", equation)]

    def _solve_hyperbola_equation(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        h, k = p.data["center"]
        a = p.data["a"]
        b = p.data["b"]
        orientation = p.data["orientation"]

        if orientation.startswith("h"):
            equation = f"(x - {float(h)})^2/{float(a**2)} - (y - {float(k)})^2/{float(b**2)} = 1"
        else:
            equation = f"(y - {float(k)})^2/{float(a**2)} - (x - {float(h)})^2/{float(b**2)} = 1"

        answer = self._answer("hyperbola_equation", "Built standard axis-aligned hyperbola equation.", {"equation": equation}, 0.98)
        return answer, [Step("Use axis-aligned hyperbola standard form", equation)]

    def _solve_translate_point(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        x, y = p.data["point"]
        translated = [x + p.data["dx"], y + p.data["dy"]]
        answer = self._answer("translate_point", "Translated point by vector.", {"point": translated}, 0.99)
        return answer, [Step("Add dx and dy to coordinates", str(translated))]

    def _solve_scale_point(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        x, y = p.data["point"]
        scaled = [x * p.data["sx"], y * p.data["sy"]]
        answer = self._answer("scale_point", "Scaled point coordinate-wise from origin.", {"point": scaled}, 0.99)
        return answer, [Step("Multiply coordinates by sx and sy", str(scaled))]

    def _solve_rotate_point(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        x, y = p.data["point"]
        theta = math.radians(p.data["angle"])
        rotated = [
            x * math.cos(theta) - y * math.sin(theta),
            x * math.sin(theta) + y * math.cos(theta),
        ]
        rotated = [0.0 if abs(value) <= self.EPSILON else value for value in rotated]
        answer = self._answer("rotate_point", "Rotated point around origin by angle in degrees.", {"point": rotated}, 0.99)
        return answer, [Step("Apply 2D rotation matrix", str(rotated))]

    def _solve_polygon_area(self, p: CoordinateGeometryProblem) -> tuple[CoordinateGeometryAnswer, list[Step]]:
        area = abs(self._shoelace(p.data["points"])) / 2
        answer = self._answer("polygon_area", "Computed polygon area using coordinate shoelace formula.", {"area": area}, 0.99)
        return answer, [Step("Use shoelace formula", str(area))]

    def _expected_value(self, p: CoordinateGeometryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["coordinate_geometry"])}

        if p.kind == "distance":
            p1, p2 = self._p1_p2(d)
            return {"key": "distance", "value": self._distance(p1, p2)}

        if p.kind == "midpoint":
            p1, p2 = self._p1_p2(d)
            return {"key": "midpoint", "value": [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]}

        if p.kind == "slope":
            p1, p2 = self._p1_p2(d)
            return {"key": "slope", "value": (p2[1] - p1[1]) / (p2[0] - p1[0])}

        if p.kind == "parallel_slopes":
            return {"key": "parallel", "value": self._close(d["m1"], d["m2"]) }

        if p.kind == "perpendicular_slopes":
            return {"key": "perpendicular", "value": self._close(d["m1"] * d["m2"], -1.0)}

        if p.kind == "line_intersection":
            a1, b1, c1 = d["line1"]
            a2, b2, c2 = d["line2"]
            det = a1 * b2 - a2 * b1
            if abs(det) <= self.EPSILON:
                return {"key": "has_unique_intersection", "value": False}
            x = (b1 * c2 - b2 * c1) / det
            y = (c1 * a2 - c2 * a1) / det
            return {"key": "intersection", "value": [x, y]}

        if p.kind == "point_line_distance":
            x0, y0 = d["point"]
            a, b, c = d["line"]
            return {"key": "distance", "value": abs(a * x0 + b * y0 + c) / math.sqrt(a * a + b * b)}

        if p.kind == "point_on_circle":
            return {"key": "on_circle", "value": self._close(self._distance(d["point"], d["center"]), d["radius"])}

        if p.kind == "circle_from_diameter":
            p1, p2 = self._p1_p2(d)
            return {"key": "radius", "value": self._distance(p1, p2) / 2}

        if p.kind == "translate_point":
            x, y = d["point"]
            return {"key": "point", "value": [x + d["dx"], y + d["dy"]]}

        if p.kind == "scale_point":
            x, y = d["point"]
            return {"key": "point", "value": [x * d["sx"], y * d["sy"]]}

        if p.kind == "rotate_point":
            x, y = d["point"]
            theta = math.radians(d["angle"])
            return {
                "key": "point",
                "value": [
                    0.0 if abs(x * math.cos(theta) - y * math.sin(theta)) <= self.EPSILON else (x * math.cos(theta) - y * math.sin(theta)),
                    0.0 if abs(x * math.sin(theta) + y * math.cos(theta)) <= self.EPSILON else (x * math.sin(theta) + y * math.cos(theta)),
                ],
            }

        if p.kind == "polygon_area":
            return {"key": "area", "value": abs(self._shoelace(d["points"])) / 2}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CoordinateGeometryAnswer:
        return CoordinateGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Geometry is interpreted in the 2D Cartesian coordinate plane.",
                "Points are represented as [x, y].",
                "Lines use standard form ax + by + c = 0 unless otherwise stated.",
                "Conics are assumed axis-aligned unless rotation is explicitly requested.",
                "Floating-point tolerance is used for equality-style checks.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for rotated conics, 3D coordinate geometry, conic classification, or analytic-geometry solver integration."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> CoordinateGeometryProblem:
        if isinstance(problem, CoordinateGeometryProblem):
            return problem
        return CoordinateGeometryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _p1_p2(data: dict[str, Any]) -> tuple[list[float], list[float]]:
        return [data["p1_x"], data["p1_y"]], [data["p2_x"], data["p2_y"]]

    @staticmethod
    def _distance(p1: list[float], p2: list[float]) -> float:
        return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)

    @classmethod
    def _line_coefficients_from_points(cls, p1: list[float], p2: list[float]) -> tuple[float, float, float]:
        if cls._distance(p1, p2) <= cls.EPSILON:
            raise ValueError("Distinct points are required to define a line.")
        x1, y1 = p1
        x2, y2 = p2
        a = y1 - y2
        b = x2 - x1
        c = x1 * y2 - x2 * y1
        return float(a), float(b), float(c)

    @classmethod
    def _shoelace(cls, points: list[list[float]]) -> float:
        if len(points) < 3:
            raise ValueError("Polygon area requires at least three points.")
        total = 0.0
        for i in range(len(points)):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % len(points)]
            total += x1 * y2 - y1 * x2
        return total

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("coordinate-geometry", "coordinate geometry")
            .replace("point-line", "point line")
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

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}.")
        return value

    @classmethod
    def _extract_nonzero_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if abs(value) <= cls.EPSILON:
            raise ValueError(f"Expected nonzero value after {anchors}.")
        return value

    @staticmethod
    def _extract_named_point(query: str, name: str) -> list[float]:
        pattern = rf"\b{re.escape(name)}\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not extract point {name}.")
        return [float(match.group(1)), float(match.group(2))]

    @staticmethod
    def _extract_two_points(query: str) -> dict[str, float]:
        p1 = re.search(r"\bp1\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
        p2 = re.search(r"\bp2\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
        if not p1 or not p2:
            raise ValueError("Expected points as 'p1 x y p2 x y'.")

        return {
            "p1_x": float(p1.group(1)),
            "p1_y": float(p1.group(2)),
            "p2_x": float(p2.group(1)),
            "p2_y": float(p2.group(2)),
        }

    @staticmethod
    def _extract_line_coefficients(query: str, name: str) -> list[float]:
        pattern = (
            rf"\b{re.escape(name)}\b.*?\ba\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            rf".*?\bb\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            rf".*?\bc\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
        )
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not extract coefficients for {name}.")
        return [float(match.group(1)), float(match.group(2)), float(match.group(3))]

    @staticmethod
    def _extract_word_after(query: str, phrase: str, default: str = "") -> str:
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z_]+)", query)
        return match.group(1) if match else default

    @staticmethod
    def _extract_point_list_after(raw: str, phrase: str) -> list[list[float]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find point-list phrase: {phrase}")

        body = raw[idx + len(phrase):]
        chunks = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        points: list[list[float]] = []

        for chunk in chunks:
            nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", chunk)
            if len(nums) >= 2:
                points.append([float(nums[0]), float(nums[1])])

        if not points:
            raise ValueError("No point list found. Use format: points x y;x y;...")

        return points

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "coordinate geometry": "coordinate_geometry",
            "distance": "distance_formula",
            "midpoint": "midpoint_formula",
            "slope": "slope",
            "line": "line_equation",
            "parallel": "parallel_lines",
            "perpendicular": "perpendicular_lines",
            "circle": "circle_equation",
            "parabola": "parabola",
            "ellipse": "ellipse",
            "hyperbola": "hyperbola",
            "translate": "translation",
            "scale": "scaling",
            "rotate": "rotation",
            "polygon area": "shoelace_formula",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "coordinate_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        if actual == math.inf or expected == math.inf:
            return actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))

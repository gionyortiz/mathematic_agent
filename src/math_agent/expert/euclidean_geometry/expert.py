"""Euclidean Geometry Expert Agent.

Complete Euclidean-geometry reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class EuclideanGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EuclideanGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EuclideanGeometryExpert(ExpertModule):
    name = "euclidean_geometry"
    description = (
        "Euclidean geometry expert for distances, midpoints, slopes, lines, triangles, circles, "
        "polygons, coordinate transformations, and geometric reasoning in flat space."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define euclidean geometry",
            "distance p1 0 0 p2 3 4",
            "midpoint p1 0 0 p2 4 6",
            "slope points p1 1 2 p2 3 6",
            "line through points p1 1 2 p2 3 6",
            "parallel slopes m1 2 m2 2",
            "perpendicular slopes m1 2 m2 -0.5",
            "pythagorean hypotenuse a 3 b 4",
            "pythagorean leg hypotenuse 5 leg 3",
            "pythagorean check a 3 b 4 c 5",
            "triangle area base 10 height 5",
            "triangle perimeter sides 3 4 5",
            "triangle missing angle a 60 b 70",
            "triangle area coordinates points 0 0;4 0;0 3",
            "circle area radius 3",
            "circle circumference radius 3",
            "arc length radius 3 angle_degrees 60",
            "sector area radius 3 angle_degrees 60",
            "rectangle area width 4 height 5",
            "polygon interior sum sides 5",
            "regular polygon interior angle sides 6",
            "regular polygon exterior angle sides 6",
            "translate point x 1 y 2 dx 3 dy 4",
            "rotate point x 1 y 0 angle_degrees 90",
            "reflect point x 2 y -3 axis x",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "euclidean geometry",
            "distance",
            "midpoint",
            "slope",
            "line through points",
            "parallel slopes",
            "perpendicular slopes",
            "pythagorean",
            "triangle area",
            "triangle perimeter",
            "circle area",
            "circle circumference",
            "arc length",
            "sector area",
            "rectangle area",
            "polygon interior sum",
            "regular polygon",
            "translate point",
            "rotate point",
            "reflect point",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "distance"):
            return self._mk("distance", raw, self._extract_two_points(q))
        if self._mentions(q, "midpoint"):
            return self._mk("midpoint", raw, self._extract_two_points(q))
        if self._mentions(q, "slope points"):
            return self._mk("slope_from_points", raw, self._extract_two_points(q))
        if self._mentions(q, "line through points"):
            return self._mk("line_through_points", raw, self._extract_two_points(q))
        if self._mentions(q, "parallel slopes"):
            return self._mk(
                "parallel_slopes",
                raw,
                {"m1": self._extract_number_after(q, ("m1", "slope1")), "m2": self._extract_number_after(q, ("m2", "slope2"))},
            )
        if self._mentions(q, "perpendicular slopes"):
            return self._mk(
                "perpendicular_slopes",
                raw,
                {"m1": self._extract_number_after(q, ("m1", "slope1")), "m2": self._extract_number_after(q, ("m2", "slope2"))},
            )
        if self._mentions(q, "pythagorean hypotenuse"):
            return self._mk(
                "pythagorean_hypotenuse",
                raw,
                {"a": self._extract_positive_number_after(q, ("a",)), "b": self._extract_positive_number_after(q, ("b",))},
            )
        if self._mentions(q, "pythagorean leg"):
            return self._mk(
                "pythagorean_leg",
                raw,
                {"hypotenuse": self._extract_positive_number_after(q, ("hypotenuse", "c")), "leg": self._extract_nonnegative_number_after(q, ("leg",))},
            )
        if self._mentions(q, "pythagorean check"):
            return self._mk(
                "pythagorean_check",
                raw,
                {"a": self._extract_positive_number_after(q, ("a",)), "b": self._extract_positive_number_after(q, ("b",)), "c": self._extract_positive_number_after(q, ("c",))},
            )
        if self._mentions(q, "triangle area coordinates"):
            return self._mk("triangle_area_coordinates", raw, {"points": self._extract_point_list_after(raw, "points")})
        if self._mentions(q, "triangle area base"):
            return self._mk(
                "triangle_area_base_height",
                raw,
                {"base": self._extract_positive_number_after(q, ("base",)), "height": self._extract_positive_number_after(q, ("height",))},
            )
        if self._mentions(q, "triangle perimeter"):
            return self._mk("triangle_perimeter", raw, {"sides": self._extract_vector_after(q, "sides")})
        if self._mentions(q, "triangle missing angle"):
            return self._mk("triangle_missing_angle", raw, {"angles": self._extract_vector_after(q, "angle")})
        if self._mentions(q, "circle circumference"):
            return self._mk("circle_circumference", raw, {"radius": self._extract_positive_number_after(q, ("radius", "r"))})
        if self._mentions(q, "circle area"):
            return self._mk("circle_area", raw, {"radius": self._extract_positive_number_after(q, ("radius", "r"))})
        if self._mentions(q, "arc length"):
            return self._mk(
                "arc_length",
                raw,
                {"radius": self._extract_positive_number_after(q, ("radius", "r")), "angle_degrees": self._extract_number_after(q, ("angle_degrees", "angle"))},
            )
        if self._mentions(q, "sector area"):
            return self._mk(
                "sector_area",
                raw,
                {"radius": self._extract_positive_number_after(q, ("radius", "r")), "angle_degrees": self._extract_number_after(q, ("angle_degrees", "angle"))},
            )
        if self._mentions(q, "rectangle area"):
            return self._mk(
                "rectangle_area",
                raw,
                {"width": self._extract_positive_number_after(q, ("width", "w")), "height": self._extract_positive_number_after(q, ("height", "h"))},
            )
        if self._mentions(q, "rectangle perimeter"):
            return self._mk(
                "rectangle_perimeter",
                raw,
                {"width": self._extract_positive_number_after(q, ("width", "w")), "height": self._extract_positive_number_after(q, ("height", "h"))},
            )
        if self._mentions(q, "polygon interior sum"):
            return self._mk("polygon_interior_sum", raw, {"sides": int(self._extract_positive_number_after(q, ("sides", "n")))})
        if self._mentions(q, "regular polygon interior angle"):
            return self._mk("regular_polygon_interior_angle", raw, {"sides": int(self._extract_positive_number_after(q, ("sides", "n")))})
        if self._mentions(q, "regular polygon exterior angle"):
            return self._mk("regular_polygon_exterior_angle", raw, {"sides": int(self._extract_positive_number_after(q, ("sides", "n")))})
        if self._mentions(q, "translate point"):
            return self._mk(
                "translate_point",
                raw,
                {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",)), "dx": self._extract_number_after(q, ("dx",)), "dy": self._extract_number_after(q, ("dy",))},
            )
        if self._mentions(q, "rotate point"):
            return self._mk(
                "rotate_point_origin",
                raw,
                {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",)), "angle_degrees": self._extract_number_after(q, ("angle_degrees", "angle"))},
            )
        if self._mentions(q, "reflect point"):
            return self._mk(
                "reflect_point",
                raw,
                {"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",)), "axis": self._extract_word_after(q, "axis", default="x")},
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse Euclidean geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "distance": self._solve_distance,
            "midpoint": self._solve_midpoint,
            "slope_from_points": self._solve_slope_from_points,
            "line_through_points": self._solve_line_through_points,
            "parallel_slopes": self._solve_parallel_slopes,
            "perpendicular_slopes": self._solve_perpendicular_slopes,
            "pythagorean_hypotenuse": self._solve_pythagorean_hypotenuse,
            "pythagorean_leg": self._solve_pythagorean_leg,
            "pythagorean_check": self._solve_pythagorean_check,
            "triangle_area_base_height": self._solve_triangle_area_base_height,
            "triangle_perimeter": self._solve_triangle_perimeter,
            "triangle_missing_angle": self._solve_triangle_missing_angle,
            "triangle_area_coordinates": self._solve_triangle_area_coordinates,
            "circle_area": self._solve_circle_area,
            "circle_circumference": self._solve_circle_circumference,
            "arc_length": self._solve_arc_length,
            "sector_area": self._solve_sector_area,
            "rectangle_area": self._solve_rectangle_area,
            "rectangle_perimeter": self._solve_rectangle_perimeter,
            "polygon_interior_sum": self._solve_polygon_interior_sum,
            "regular_polygon_interior_angle": self._solve_regular_polygon_interior_angle,
            "regular_polygon_exterior_angle": self._solve_regular_polygon_exterior_angle,
            "translate_point": self._solve_translate_point,
            "rotate_point_origin": self._solve_rotate_point_origin,
            "reflect_point": self._solve_reflect_point,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown Euclidean geometry kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, EuclideanGeometryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, EuclideanGeometryAnswer):
            return f"Euclidean geometry result: {answer}"
        lines = [
            "Euclidean Geometry Expert Decision",
            "----------------------------------",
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

    def _solve_definition(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("euclidean_geometry"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_distance(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        distance = math.hypot(p.data["p2_x"] - p.data["p1_x"], p.data["p2_y"] - p.data["p1_y"])
        answer = self._answer("distance", "Computed distance between two points.", {"distance": distance}, 0.99)
        return answer, [Step("Use sqrt((x2-x1)^2+(y2-y1)^2)", str(distance))]

    def _solve_midpoint(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        midpoint = [(p.data["p1_x"] + p.data["p2_x"]) / 2, (p.data["p1_y"] + p.data["p2_y"]) / 2]
        answer = self._answer("midpoint", "Computed midpoint of segment.", {"midpoint": midpoint}, 0.99)
        return answer, [Step("Average coordinates componentwise", str(midpoint))]

    def _solve_slope_from_points(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        dx = p.data["p2_x"] - p.data["p1_x"]
        dy = p.data["p2_y"] - p.data["p1_y"]
        if abs(dx) < self.EPSILON:
            raise ValueError("Slope is undefined for vertical lines.")
        slope = dy / dx
        answer = self._answer("slope_from_points", "Computed slope from two points.", {"slope": slope}, 0.99)
        return answer, [Step("Use rise over run", str(slope))]

    def _solve_line_through_points(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        dx = p.data["p2_x"] - p.data["p1_x"]
        dy = p.data["p2_y"] - p.data["p1_y"]
        if abs(dx) < self.EPSILON:
            answer = self._answer("line_through_points", "Constructed vertical line through two points.", {"vertical": True, "x": p.data["p1_x"]}, 0.98)
            return answer, [Step("Vertical line x = constant", str(p.data["p1_x"]))]
        slope = dy / dx
        intercept = p.data["p1_y"] - slope * p.data["p1_x"]
        answer = self._answer("line_through_points", "Computed line equation through two points.", {"slope": slope, "intercept": intercept}, 0.99)
        return answer, [Step("Use y=mx+b with point substitution", f"m={slope}, b={intercept}")]

    def _solve_parallel_slopes(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        parallel = self._close(p.data["m1"], p.data["m2"])
        answer = self._answer("parallel_slopes", "Checked whether slopes are equal.", {"parallel": parallel}, 0.99)
        return answer, [Step("Parallel nonvertical lines have equal slopes", str(parallel))]

    def _solve_perpendicular_slopes(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        perpendicular = self._close(p.data["m1"] * p.data["m2"], -1.0)
        answer = self._answer("perpendicular_slopes", "Checked whether slopes are negative reciprocals.", {"perpendicular": perpendicular}, 0.99)
        return answer, [Step("Perpendicular slopes multiply to -1", str(perpendicular))]

    def _solve_pythagorean_hypotenuse(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        hypotenuse = math.hypot(p.data["a"], p.data["b"])
        answer = self._answer("pythagorean_hypotenuse", "Computed hypotenuse from legs.", {"hypotenuse": hypotenuse}, 0.99)
        return answer, [Step("Use sqrt(a^2+b^2)", str(hypotenuse))]

    def _solve_pythagorean_leg(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        leg_sq = p.data["hypotenuse"] ** 2 - p.data["leg"] ** 2
        if leg_sq < -self.EPSILON:
            raise ValueError("No real triangle leg satisfies these values.")
        leg = math.sqrt(max(0.0, leg_sq))
        answer = self._answer("pythagorean_leg", "Computed missing leg from hypotenuse and known leg.", {"leg": leg}, 0.99)
        return answer, [Step("Use c^2-a^2=b^2", str(leg))]

    def _solve_pythagorean_check(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        right = self._close(p.data["a"] ** 2 + p.data["b"] ** 2, p.data["c"] ** 2)
        answer = self._answer("pythagorean_check", "Checked Pythagorean relation.", {"is_right_triangle": right}, 0.99)
        return answer, [Step("Verify a^2+b^2=c^2", str(right))]

    def _solve_triangle_area_base_height(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        area = 0.5 * p.data["base"] * p.data["height"]
        answer = self._answer("triangle_area_base_height", "Computed triangle area from base and height.", {"area": area}, 0.99)
        return answer, [Step("Use 1/2 base*height", str(area))]

    def _solve_triangle_perimeter(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        sides = p.data["sides"]
        if len(sides) != 3:
            raise ValueError("Triangle perimeter expects three side lengths.")
        valid = self._valid_triangle(sides)
        perimeter = sum(sides)
        answer = self._answer("triangle_perimeter", "Computed triangle perimeter and validity.", {"perimeter": perimeter, "valid_triangle": valid}, 0.99)
        return answer, [Step("Sum side lengths and check triangle inequality", str(answer.result))]

    def _solve_triangle_missing_angle(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        angle = 180 - sum(p.data["angles"])
        answer = self._answer("triangle_missing_angle", "Computed missing triangle angle.", {"angle": angle}, 0.99)
        return answer, [Step("Use triangle angle sum 180 degrees", str(angle))]

    def _solve_triangle_area_coordinates(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        points = p.data["points"]
        if len(points) != 3:
            raise ValueError("Triangle area by coordinates expects exactly three points.")
        area = abs(
            points[0][0] * (points[1][1] - points[2][1])
            + points[1][0] * (points[2][1] - points[0][1])
            + points[2][0] * (points[0][1] - points[1][1])
        ) / 2
        answer = self._answer("triangle_area_coordinates", "Computed triangle area from coordinates.", {"area": area}, 0.99)
        return answer, [Step("Use shoelace formula", str(area))]

    def _solve_circle_area(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        area = math.pi * p.data["radius"] ** 2
        answer = self._answer("circle_area", "Computed circle area.", {"area": area}, 0.99)
        return answer, [Step("Use pi*r^2", str(area))]

    def _solve_circle_circumference(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        circumference = 2 * math.pi * p.data["radius"]
        answer = self._answer("circle_circumference", "Computed circle circumference.", {"circumference": circumference}, 0.99)
        return answer, [Step("Use 2*pi*r", str(circumference))]

    def _solve_arc_length(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        theta = math.radians(p.data["angle_degrees"])
        arc = p.data["radius"] * theta
        answer = self._answer("arc_length", "Computed arc length.", {"arc_length": arc}, 0.99)
        return answer, [Step("Convert degrees to radians and use r*theta", str(arc))]

    def _solve_sector_area(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        theta = math.radians(p.data["angle_degrees"])
        area = 0.5 * p.data["radius"] ** 2 * theta
        answer = self._answer("sector_area", "Computed sector area.", {"area": area}, 0.99)
        return answer, [Step("Use 1/2*r^2*theta", str(area))]

    def _solve_rectangle_area(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        area = p.data["width"] * p.data["height"]
        answer = self._answer("rectangle_area", "Computed rectangle area.", {"area": area}, 0.99)
        return answer, [Step("Use width*height", str(area))]

    def _solve_rectangle_perimeter(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        perimeter = 2 * (p.data["width"] + p.data["height"])
        answer = self._answer("rectangle_perimeter", "Computed rectangle perimeter.", {"perimeter": perimeter}, 0.99)
        return answer, [Step("Use 2(width+height)", str(perimeter))]

    def _solve_polygon_interior_sum(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        sides = p.data["sides"]
        if sides < 3:
            raise ValueError("Polygon must have at least 3 sides.")
        total = (sides - 2) * 180
        answer = self._answer("polygon_interior_sum", "Computed polygon interior-angle sum.", {"sum_degrees": total}, 0.99)
        return answer, [Step("Use (n-2)*180 degrees", str(total))]

    def _solve_regular_polygon_interior_angle(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        sides = p.data["sides"]
        if sides < 3:
            raise ValueError("Regular polygon must have at least 3 sides.")
        angle = ((sides - 2) * 180) / sides
        answer = self._answer("regular_polygon_interior_angle", "Computed regular polygon interior angle.", {"angle_degrees": angle}, 0.99)
        return answer, [Step("Use ((n-2)*180)/n", str(angle))]

    def _solve_regular_polygon_exterior_angle(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        sides = p.data["sides"]
        if sides < 3:
            raise ValueError("Regular polygon must have at least 3 sides.")
        angle = 360 / sides
        answer = self._answer("regular_polygon_exterior_angle", "Computed regular polygon exterior angle.", {"angle_degrees": angle}, 0.99)
        return answer, [Step("Use 360/n", str(angle))]

    def _solve_translate_point(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        point = [p.data["x"] + p.data["dx"], p.data["y"] + p.data["dy"]]
        answer = self._answer("translate_point", "Translated a point by a vector.", {"point": point}, 0.99)
        return answer, [Step("Add translation vector to coordinates", str(point))]

    def _solve_rotate_point_origin(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        theta = math.radians(p.data["angle_degrees"])
        x = p.data["x"]
        y = p.data["y"]
        rotated = [x * math.cos(theta) - y * math.sin(theta), x * math.sin(theta) + y * math.cos(theta)]
        answer = self._answer("rotate_point_origin", "Rotated a point about the origin.", {"point": rotated}, 0.99)
        return answer, [Step("Apply rotation matrix", str(rotated))]

    def _solve_reflect_point(self, p: EuclideanGeometryProblem) -> tuple[EuclideanGeometryAnswer, list[Step]]:
        axis = p.data["axis"].lower()
        if axis == "x":
            point = [p.data["x"], -p.data["y"]]
        elif axis == "y":
            point = [-p.data["x"], p.data["y"]]
        else:
            raise ValueError("Axis must be x or y.")
        answer = self._answer("reflect_point", "Reflected a point across a coordinate axis.", {"point": point}, 0.99)
        return answer, [Step("Flip the coordinate perpendicular to the axis", str(point))]

    def _expected_value(self, p: EuclideanGeometryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "distance":
            return {"key": "distance", "value": math.hypot(d["p2_x"] - d["p1_x"], d["p2_y"] - d["p1_y"])}
        if p.kind == "midpoint":
            return {"key": "midpoint", "value": [(d["p1_x"] + d["p2_x"]) / 2, (d["p1_y"] + d["p2_y"]) / 2]}
        if p.kind == "slope_from_points":
            return {"key": "slope", "value": (d["p2_y"] - d["p1_y"]) / (d["p2_x"] - d["p1_x"])}
        if p.kind == "line_through_points":
            dx = d["p2_x"] - d["p1_x"]
            if abs(dx) < self.EPSILON:
                return {"key": "vertical", "value": True}
            return {"key": "slope", "value": (d["p2_y"] - d["p1_y"]) / dx}
        if p.kind == "parallel_slopes":
            return {"key": "parallel", "value": self._close(d["m1"], d["m2"])}
        if p.kind == "perpendicular_slopes":
            return {"key": "perpendicular", "value": self._close(d["m1"] * d["m2"], -1.0)}
        if p.kind == "pythagorean_hypotenuse":
            return {"key": "hypotenuse", "value": math.hypot(d["a"], d["b"])}
        if p.kind == "pythagorean_leg":
            return {"key": "leg", "value": math.sqrt(max(0.0, d["hypotenuse"] ** 2 - d["leg"] ** 2))}
        if p.kind == "pythagorean_check":
            return {"key": "is_right_triangle", "value": self._close(d["a"] ** 2 + d["b"] ** 2, d["c"] ** 2)}
        if p.kind == "triangle_area_base_height":
            return {"key": "area", "value": 0.5 * d["base"] * d["height"]}
        if p.kind == "triangle_perimeter":
            return {"key": "perimeter", "value": sum(d["sides"]), "valid_triangle": self._valid_triangle(d["sides"])}
        if p.kind == "triangle_missing_angle":
            return {"key": "angle", "value": 180 - sum(d["angles"])}
        if p.kind == "triangle_area_coordinates":
            pts = d["points"]
            return {
                "key": "area",
                "value": abs(
                    pts[0][0] * (pts[1][1] - pts[2][1])
                    + pts[1][0] * (pts[2][1] - pts[0][1])
                    + pts[2][0] * (pts[0][1] - pts[1][1])
                ) / 2,
            }
        if p.kind == "circle_area":
            return {"key": "area", "value": math.pi * d["radius"] ** 2}
        if p.kind == "circle_circumference":
            return {"key": "circumference", "value": 2 * math.pi * d["radius"]}
        if p.kind == "arc_length":
            return {"key": "arc_length", "value": d["radius"] * math.radians(d["angle_degrees"])}
        if p.kind == "sector_area":
            return {"key": "area", "value": 0.5 * d["radius"] ** 2 * math.radians(d["angle_degrees"])}
        if p.kind == "rectangle_area":
            return {"key": "area", "value": d["width"] * d["height"]}
        if p.kind == "rectangle_perimeter":
            return {"key": "perimeter", "value": 2 * (d["width"] + d["height"])}
        if p.kind == "polygon_interior_sum":
            return {"key": "sum_degrees", "value": (d["sides"] - 2) * 180}
        if p.kind == "regular_polygon_interior_angle":
            return {"key": "angle_degrees", "value": ((d["sides"] - 2) * 180) / d["sides"]}
        if p.kind == "regular_polygon_exterior_angle":
            return {"key": "angle_degrees", "value": 360 / d["sides"]}
        if p.kind == "translate_point":
            return {"key": "point", "value": [d["x"] + d["dx"], d["y"] + d["dy"]]}
        if p.kind == "rotate_point_origin":
            theta = math.radians(d["angle_degrees"])
            return {"key": "point", "value": [d["x"] * math.cos(theta) - d["y"] * math.sin(theta), d["x"] * math.sin(theta) + d["y"] * math.cos(theta)]}
        if p.kind == "reflect_point":
            axis = d["axis"].lower()
            if axis == "x":
                value = [d["x"], -d["y"]]
            elif axis == "y":
                value = [-d["x"], d["y"]]
            else:
                raise ValueError("Axis must be x or y.")
            return {"key": "point", "value": value}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> EuclideanGeometryAnswer:
        return EuclideanGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Coordinates are interpreted in a standard Cartesian plane.",
                "Angles are measured in degrees unless explicitly converted to radians.",
                "Geometry is Euclidean and flat-space formulas apply.",
                "Line and slope formulas assume nonvertical lines unless a vertical case is returned explicitly.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for analytic geometry, coordinate proofs, circle theorems, similarity, congruence, or polygon decomposition.",
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> EuclideanGeometryProblem:
        if isinstance(problem, EuclideanGeometryProblem):
            return problem
        return EuclideanGeometryProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return EuclideanGeometryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("euclidean-geometry", "euclidean geometry").replace("angle degrees", "angle_degrees").replace("angle in degrees", "angle_degrees").split())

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
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_two_points(query: str) -> dict[str, float]:
        p1 = re.search(r"\bp1\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
        p2 = re.search(r"\bp2\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query)
        if not p1 or not p2:
            raise ValueError("Expected points as 'p1 x y p2 x y'.")
        return {"p1_x": float(p1.group(1)), "p1_y": float(p1.group(2)), "p2_x": float(p2.group(1)), "p2_y": float(p2.group(2))}

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = query[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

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
    def _extract_word_after(query: str, phrase: str, default: str = "") -> str:
        match = re.search(rf"\b{re.escape(phrase)}\b\s+([a-zA-Z_][a-zA-Z0-9_]*)", query)
        return match.group(1) if match else default

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "euclidean geometry": "euclidean_geometry",
            "parallel": "parallel_lines",
            "distance": "distance_formula",
            "midpoint": "midpoint_formula",
            "slope": "slope",
            "line": "lines",
            "pythagorean": "pythagorean_theorem",
            "triangle": "triangles",
            "circle": "circles",
            "arc": "arc_length",
            "sector": "sector_area",
            "rectangle": "rectangles",
            "polygon": "polygons",
            "translate": "translation",
            "rotate": "rotation",
            "reflect": "reflection",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "euclidean_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-8) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))

    def _valid_triangle(self, sides: list[float]) -> bool:
        a, b, c = sides
        return a > 0 and b > 0 and c > 0 and a + b > c and a + c > b and b + c > a
"""Computational Geometry Expert Agent.

Complete computational-geometry reasoning subsystem.

Handles:
- 2D points and vectors
- Euclidean distance
- midpoint
- orientation test
- cross product
- dot product
- segment intersection
- point on segment
- line equation through two points
- point-to-line distance
- polygon area using shoelace formula
- polygon perimeter
- point-in-polygon test
- convex hull using monotonic chain
- bounding box
- closest pair brute force
- triangle area
- barycentric coordinates
- circle from center/radius
- point-in-circle check
- circle-circle intersection basics
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ComputationalGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ComputationalGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ComputationalGeometryExpert(ExpertModule):
    name = "computational_geometry"
    description = (
        "Computational geometry expert for 2D geometric algorithms: points, vectors, "
        "orientation tests, segment intersection, polygon area/perimeter, point-in-polygon, "
        "convex hulls, bounding boxes, closest-pair brute force, barycentric coordinates, "
        "point-line distance, and circle intersection basics."
    )

    EPSILON = 1e-9

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define computational geometry",
            "distance p1 0 0 p2 3 4",
            "midpoint p1 0 0 p2 4 6",
            "dot p1 1 2 p2 3 4",
            "cross p1 1 2 p2 3 4",
            "orientation a 0 0 b 1 0 c 1 1",
            "point on segment p 1 1 a 0 0 b 2 2",
            "segments intersect a 0 0 b 2 2 c 0 2 d 2 0",
            "line equation p1 0 0 p2 2 2",
            "point line distance p 1 0 a 0 0 b 2 2",
            "triangle area a 0 0 b 4 0 c 0 3",
            "polygon area points 0 0;4 0;4 3;0 3",
            "polygon perimeter points 0 0;4 0;4 3;0 3",
            "point in polygon point 2 1 polygon 0 0;4 0;4 3;0 3",
            "convex hull points 0 0;1 1;2 0;1 0;0 2",
            "bounding box points 0 0;4 1;-1 3",
            "closest pair points 0 0;3 4;1 1;2 2",
            "barycentric point 1 1 triangle 0 0;4 0;0 4",
            "circle point test point 3 4 center 0 0 radius 5",
            "circle circle intersection c1 0 0 r1 5 c2 8 0 r2 5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "computational geometry",
            "geometry algorithm",
            "orientation",
            "cross product",
            "dot product",
            "segment intersection",
            "segments intersect",
            "point on segment",
            "line equation",
            "point line distance",
            "polygon area",
            "polygon perimeter",
            "point in polygon",
            "convex hull",
            "bounding box",
            "closest pair",
            "barycentric",
            "circle point",
            "circle circle intersection",
            "shoelace",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ComputationalGeometryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "point line distance"):
            return ComputationalGeometryProblem(
                kind="point_line_distance",
                raw_query=raw,
                data={
                    "p": self._extract_named_point(q, "p"),
                    "a": self._extract_named_point(q, "a"),
                    "b": self._extract_named_point(q, "b"),
                },
            ).__dict__

        if self._mentions(q, "distance"):
            return ComputationalGeometryProblem(
                kind="distance",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "midpoint"):
            return ComputationalGeometryProblem(
                kind="midpoint",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "dot"):
            return ComputationalGeometryProblem(
                kind="dot_product",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "cross"):
            return ComputationalGeometryProblem(
                kind="cross_product_2d",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "orientation"):
            return ComputationalGeometryProblem(
                kind="orientation",
                raw_query=raw,
                data={
                    "a": self._extract_named_point(q, "a"),
                    "b": self._extract_named_point(q, "b"),
                    "c": self._extract_named_point(q, "c"),
                },
            ).__dict__

        if self._mentions(q, "point on segment"):
            return ComputationalGeometryProblem(
                kind="point_on_segment",
                raw_query=raw,
                data={
                    "p": self._extract_named_point(q, "p"),
                    "a": self._extract_named_point(q, "a"),
                    "b": self._extract_named_point(q, "b"),
                },
            ).__dict__

        if self._mentions(q, "segments intersect"):
            return ComputationalGeometryProblem(
                kind="segment_intersection",
                raw_query=raw,
                data={
                    "a": self._extract_named_point(q, "a"),
                    "b": self._extract_named_point(q, "b"),
                    "c": self._extract_named_point(q, "c"),
                    "d": self._extract_named_point(q, "d"),
                },
            ).__dict__

        if self._mentions(q, "line equation"):
            return ComputationalGeometryProblem(
                kind="line_equation",
                raw_query=raw,
                data=self._extract_two_points(q),
            ).__dict__

        if self._mentions(q, "triangle area"):
            return ComputationalGeometryProblem(
                kind="triangle_area",
                raw_query=raw,
                data={
                    "a": self._extract_named_point(q, "a"),
                    "b": self._extract_named_point(q, "b"),
                    "c": self._extract_named_point(q, "c"),
                },
            ).__dict__

        if self._mentions(q, "polygon area"):
            return ComputationalGeometryProblem(
                kind="polygon_area",
                raw_query=raw,
                data={"points": self._extract_point_list(raw)},
            ).__dict__

        if self._mentions(q, "polygon perimeter"):
            return ComputationalGeometryProblem(
                kind="polygon_perimeter",
                raw_query=raw,
                data={"points": self._extract_point_list(raw)},
            ).__dict__

        if self._mentions(q, "point in polygon"):
            return ComputationalGeometryProblem(
                kind="point_in_polygon",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "polygon": self._extract_point_list_after(raw, "polygon"),
                },
            ).__dict__

        if self._mentions(q, "convex hull"):
            return ComputationalGeometryProblem(
                kind="convex_hull",
                raw_query=raw,
                data={"points": self._extract_point_list(raw)},
            ).__dict__

        if self._mentions(q, "bounding box"):
            return ComputationalGeometryProblem(
                kind="bounding_box",
                raw_query=raw,
                data={"points": self._extract_point_list(raw)},
            ).__dict__

        if self._mentions(q, "closest pair"):
            return ComputationalGeometryProblem(
                kind="closest_pair_bruteforce",
                raw_query=raw,
                data={"points": self._extract_point_list(raw)},
            ).__dict__

        if self._mentions(q, "barycentric"):
            return ComputationalGeometryProblem(
                kind="barycentric_coordinates",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "triangle": self._extract_point_list_after(raw, "triangle"),
                },
            ).__dict__

        if self._mentions(q, "circle point test"):
            return ComputationalGeometryProblem(
                kind="point_in_circle",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "center": self._extract_named_point(q, "center"),
                    "radius": self._extract_number_after(q, ("radius", "r")),
                },
            ).__dict__

        if self._mentions(q, "circle circle intersection"):
            return ComputationalGeometryProblem(
                kind="circle_circle_intersection",
                raw_query=raw,
                data={
                    "c1": self._extract_named_point(q, "c1"),
                    "r1": self._extract_number_after(q, ("r1",)),
                    "c2": self._extract_named_point(q, "c2"),
                    "r2": self._extract_number_after(q, ("r2",)),
                },
            ).__dict__

        raise ValueError("Could not parse computational geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "distance": self._solve_distance,
            "midpoint": self._solve_midpoint,
            "dot_product": self._solve_dot_product,
            "cross_product_2d": self._solve_cross_product,
            "orientation": self._solve_orientation,
            "point_on_segment": self._solve_point_on_segment,
            "segment_intersection": self._solve_segment_intersection,
            "line_equation": self._solve_line_equation,
            "point_line_distance": self._solve_point_line_distance,
            "triangle_area": self._solve_triangle_area,
            "polygon_area": self._solve_polygon_area,
            "polygon_perimeter": self._solve_polygon_perimeter,
            "point_in_polygon": self._solve_point_in_polygon,
            "convex_hull": self._solve_convex_hull,
            "bounding_box": self._solve_bounding_box,
            "closest_pair_bruteforce": self._solve_closest_pair,
            "barycentric_coordinates": self._solve_barycentric,
            "point_in_circle": self._solve_point_in_circle,
            "circle_circle_intersection": self._solve_circle_circle_intersection,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown computational geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ComputationalGeometryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ComputationalGeometryAnswer):
            return f"Computational geometry result: {answer}"

        lines = [
            "Computational Geometry Expert Decision",
            "--------------------------------------",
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

    def _solve_definition(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("computational_geometry"))

        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_distance(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        distance = self._distance(p1, p2)

        answer = self._answer("distance", "Computed Euclidean distance.", {"distance": distance}, 0.99)
        return answer, [Step("Use sqrt((x2-x1)^2+(y2-y1)^2)", str(distance))]

    def _solve_midpoint(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        midpoint = self._point((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)

        answer = self._answer("midpoint", "Computed midpoint of two points.", {"midpoint": midpoint}, 0.99)
        return answer, [Step("Average coordinates", str(midpoint))]

    def _solve_dot_product(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        dot = p1[0] * p2[0] + p1[1] * p2[1]

        answer = self._answer("dot_product", "Computed 2D dot product.", {"dot_product": dot}, 0.99)
        return answer, [Step("Use x1*x2+y1*y2", str(dot))]

    def _solve_cross_product(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        cross = self._cross(p1, p2)

        answer = self._answer("cross_product_2d", "Computed scalar 2D cross product.", {"cross_product": cross}, 0.99)
        return answer, [Step("Use x1*y2-y1*x2", str(cross))]

    def _solve_orientation(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        value = self._orientation_value(a, b, c)
        label = self._orientation_label(value)

        answer = self._answer(
            "orientation",
            "Computed orientation of ordered triple.",
            {"orientation_value": value, "orientation": label},
            0.99,
        )
        return answer, [Step("Use cross((b-a),(c-a))", f"{value} => {label}")]

    def _solve_point_on_segment(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        point = p.data["p"]
        a = p.data["a"]
        b = p.data["b"]
        on_segment = self._point_on_segment(point, a, b)

        answer = self._answer(
            "point_on_segment",
            "Checked whether point lies on segment.",
            {"on_segment": on_segment},
            0.99,
        )
        return answer, [Step("Check collinearity and bounding box", str(on_segment))]

    def _solve_segment_intersection(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        d = p.data["d"]
        intersects = self._segments_intersect(a, b, c, d)

        answer = self._answer(
            "segment_intersection",
            "Checked whether two line segments intersect.",
            {"intersects": intersects},
            0.99,
        )
        return answer, [Step("Use orientation tests plus endpoint cases", str(intersects))]

    def _solve_line_equation(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        a = p1[1] - p2[1]
        b = p2[0] - p1[0]
        c = p1[0] * p2[1] - p2[0] * p1[1]

        answer = self._answer(
            "line_equation",
            "Computed line equation ax + by + c = 0.",
            {"a": a, "b": b, "c": c, "equation": f"{a}x + {b}y + {c} = 0"},
            0.99,
        )
        return answer, [Step("Build line through two points", f"{a}x + {b}y + {c} = 0")]

    def _solve_point_line_distance(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        point = p.data["p"]
        a = p.data["a"]
        b = p.data["b"]

        numerator = abs((b[0] - a[0]) * (a[1] - point[1]) - (a[0] - point[0]) * (b[1] - a[1]))
        denominator = self._distance(a, b)
        if denominator <= self.EPSILON:
            raise ValueError("Line requires two distinct points.")
        distance = numerator / denominator

        answer = self._answer("point_line_distance", "Computed point-to-line distance.", {"distance": distance}, 0.99)
        return answer, [Step("Use cross product area divided by base length", str(distance))]

    def _solve_triangle_area(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        area = abs(self._orientation_value(a, b, c)) / 2

        answer = self._answer("triangle_area", "Computed triangle area.", {"area": area}, 0.99)
        return answer, [Step("Use half absolute cross product", str(area))]

    def _solve_polygon_area(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        points = p.data["points"]
        area = abs(self._shoelace(points)) / 2

        answer = self._answer("polygon_area", "Computed polygon area using shoelace formula.", {"area": area}, 0.99)
        return answer, [Step("Apply shoelace formula", str(area))]

    def _solve_polygon_perimeter(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        points = p.data["points"]
        perimeter = sum(self._distance(points[i], points[(i + 1) % len(points)]) for i in range(len(points)))

        answer = self._answer("polygon_perimeter", "Computed closed polygon perimeter.", {"perimeter": perimeter}, 0.99)
        return answer, [Step("Sum edge lengths", str(perimeter))]

    def _solve_point_in_polygon(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        point = p.data["point"]
        polygon = p.data["polygon"]
        inside = self._point_in_polygon(point, polygon)

        answer = self._answer("point_in_polygon", "Checked point-in-polygon using ray casting.", {"inside": inside}, 0.97)
        return answer, [Step("Ray casting crossing count", str(inside))]

    def _solve_convex_hull(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        points = p.data["points"]
        hull = self._convex_hull(points)

        answer = self._answer("convex_hull", "Computed convex hull using monotonic chain.", {"hull": hull, "hull_size": len(hull)}, 0.98)
        return answer, [Step("Build lower and upper hulls", str(hull))]

    def _solve_bounding_box(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        points = p.data["points"]
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        box = {
            "min_x": min(xs),
            "min_y": min(ys),
            "max_x": max(xs),
            "max_y": max(ys),
        }

        answer = self._answer("bounding_box", "Computed axis-aligned bounding box.", {"bounding_box": box}, 0.99)
        return answer, [Step("Take min/max x and y", str(box))]

    def _solve_closest_pair(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        points = p.data["points"]
        if len(points) < 2:
            raise ValueError("Closest pair requires at least two points.")

        best_pair = None
        best_distance = math.inf

        for a, b in itertools.combinations(points, 2):
            distance = self._distance(a, b)
            if distance < best_distance:
                best_distance = distance
                best_pair = [a, b]

        answer = self._answer(
            "closest_pair_bruteforce",
            "Computed closest pair by brute force.",
            {"closest_pair": best_pair, "distance": best_distance},
            0.98,
        )
        return answer, [Step("Check all point pairs", f"{best_pair} distance={best_distance}")]

    def _solve_barycentric(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        point = p.data["point"]
        triangle = p.data["triangle"]

        if len(triangle) != 3:
            raise ValueError("Barycentric coordinates require exactly three triangle points.")

        a, b, c = triangle
        denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denom) <= self.EPSILON:
            raise ValueError("Triangle is degenerate.")

        alpha = ((b[1] - c[1]) * (point[0] - c[0]) + (c[0] - b[0]) * (point[1] - c[1])) / denom
        beta = ((c[1] - a[1]) * (point[0] - c[0]) + (a[0] - c[0]) * (point[1] - c[1])) / denom
        gamma = 1 - alpha - beta
        inside = alpha >= -self.EPSILON and beta >= -self.EPSILON and gamma >= -self.EPSILON

        answer = self._answer(
            "barycentric_coordinates",
            "Computed barycentric coordinates relative to triangle.",
            {"alpha": alpha, "beta": beta, "gamma": gamma, "inside_triangle": inside},
            0.98,
        )
        return answer, [Step("Solve affine coordinate weights", f"({alpha}, {beta}, {gamma})")]

    def _solve_point_in_circle(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        point = p.data["point"]
        center = p.data["center"]
        radius = self._positive(p.data["radius"], "radius")
        distance = self._distance(point, center)
        inside = distance <= radius + self.EPSILON

        answer = self._answer("point_in_circle", "Checked point inside/on circle.", {"distance": distance, "inside_or_on": inside}, 0.99)
        return answer, [Step("Compare distance to radius", str(inside))]

    def _solve_circle_circle_intersection(self, p: ComputationalGeometryProblem) -> tuple[ComputationalGeometryAnswer, list[Step]]:
        c1 = p.data["c1"]
        c2 = p.data["c2"]
        r1 = self._positive(p.data["r1"], "r1")
        r2 = self._positive(p.data["r2"], "r2")
        d = self._distance(c1, c2)

        if d > r1 + r2 + self.EPSILON:
            status = "separate"
            intersections = []
        elif d < abs(r1 - r2) - self.EPSILON:
            status = "contained"
            intersections = []
        elif d <= self.EPSILON and abs(r1 - r2) <= self.EPSILON:
            status = "coincident"
            intersections = []
        else:
            a = (r1**2 - r2**2 + d**2) / (2 * d)
            h_sq = r1**2 - a**2
            h = math.sqrt(max(0.0, h_sq))

            x0 = c1[0] + a * (c2[0] - c1[0]) / d
            y0 = c1[1] + a * (c2[1] - c1[1]) / d

            rx = -(c2[1] - c1[1]) * (h / d)
            ry = (c2[0] - c1[0]) * (h / d)

            p1 = self._point(x0 + rx, y0 + ry)
            p2 = self._point(x0 - rx, y0 - ry)

            if self._distance(p1, p2) <= self.EPSILON:
                status = "tangent"
                intersections = [p1]
            else:
                status = "two intersections"
                intersections = [p1, p2]

        answer = self._answer(
            "circle_circle_intersection",
            "Classified and computed circle-circle intersections when finite.",
            {"status": status, "distance_between_centers": d, "intersections": intersections},
            0.96,
        )
        return answer, [Step("Use circle-circle intersection geometry", status)]

    def _expected_value(self, p: ComputationalGeometryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "distance":
            p1, p2 = self._p1_p2(d)
            return {"key": "distance", "value": self._distance(p1, p2)}

        if p.kind == "midpoint":
            p1, p2 = self._p1_p2(d)
            return {"key": "midpoint", "value": self._point((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)}

        if p.kind == "dot_product":
            p1, p2 = self._p1_p2(d)
            return {"key": "dot_product", "value": p1[0] * p2[0] + p1[1] * p2[1]}

        if p.kind == "cross_product_2d":
            p1, p2 = self._p1_p2(d)
            return {"key": "cross_product", "value": self._cross(p1, p2)}

        if p.kind == "orientation":
            return {"key": "orientation_value", "value": self._orientation_value(d["a"], d["b"], d["c"])}

        if p.kind == "polygon_area":
            return {"key": "area", "value": abs(self._shoelace(d["points"])) / 2}

        if p.kind == "polygon_perimeter":
            points = d["points"]
            perimeter = sum(self._distance(points[i], points[(i + 1) % len(points)]) for i in range(len(points)))
            return {"key": "perimeter", "value": perimeter}

        if p.kind == "point_in_circle":
            return {"key": "distance", "value": self._distance(d["point"], d["center"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ComputationalGeometryAnswer:
        return ComputationalGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "All geometry is 2D Euclidean geometry unless stated otherwise.",
                "Points are represented as [x,y].",
                "Floating-point tolerance is used for collinearity and intersection tests.",
                "Algorithms are baseline exact/educational versions; large-scale production versions may need spatial indexing or robust predicates.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Delaunay triangulation, Voronoi diagrams, sweep-line intersections, polygon clipping, or robust predicates."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ComputationalGeometryProblem:
        if isinstance(problem, ComputationalGeometryProblem):
            return problem
        return ComputationalGeometryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _point(x: float, y: float) -> list[float]:
        x = 0.0 if abs(x) < 1e-12 else float(x)
        y = 0.0 if abs(y) < 1e-12 else float(y)
        return [x, y]

    @staticmethod
    def _p1_p2(data: dict[str, Any]) -> tuple[list[float], list[float]]:
        return [data["p1_x"], data["p1_y"]], [data["p2_x"], data["p2_y"]]

    @staticmethod
    def _distance(a: list[float], b: list[float]) -> float:
        return math.hypot(b[0] - a[0], b[1] - a[1])

    @staticmethod
    def _cross(a: list[float], b: list[float]) -> float:
        return a[0] * b[1] - a[1] * b[0]

    @classmethod
    def _orientation_value(cls, a: list[float], b: list[float], c: list[float]) -> float:
        return cls._cross([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]])

    @classmethod
    def _orientation_label(cls, value: float) -> str:
        if abs(value) <= cls.EPSILON:
            return "collinear"
        if value > 0:
            return "counterclockwise"
        return "clockwise"

    @classmethod
    def _point_on_segment(cls, p: list[float], a: list[float], b: list[float]) -> bool:
        if abs(cls._orientation_value(a, b, p)) > cls.EPSILON:
            return False
        return (
            min(a[0], b[0]) - cls.EPSILON <= p[0] <= max(a[0], b[0]) + cls.EPSILON
            and min(a[1], b[1]) - cls.EPSILON <= p[1] <= max(a[1], b[1]) + cls.EPSILON
        )

    @classmethod
    def _segments_intersect(cls, a: list[float], b: list[float], c: list[float], d: list[float]) -> bool:
        o1 = cls._orientation_value(a, b, c)
        o2 = cls._orientation_value(a, b, d)
        o3 = cls._orientation_value(c, d, a)
        o4 = cls._orientation_value(c, d, b)

        if cls._orientation_label(o1) != cls._orientation_label(o2) and cls._orientation_label(o3) != cls._orientation_label(o4):
            return True

        return (
            cls._point_on_segment(c, a, b)
            or cls._point_on_segment(d, a, b)
            or cls._point_on_segment(a, c, d)
            or cls._point_on_segment(b, c, d)
        )

    @staticmethod
    def _shoelace(points: list[list[float]]) -> float:
        if len(points) < 3:
            raise ValueError("Polygon requires at least three points.")

        total = 0.0
        for i in range(len(points)):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % len(points)]
            total += x1 * y2 - y1 * x2
        return total

    @classmethod
    def _point_in_polygon(cls, point: list[float], polygon: list[list[float]]) -> bool:
        inside = False
        x, y = point

        for i in range(len(polygon)):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % len(polygon)]

            if cls._point_on_segment(point, [x1, y1], [x2, y2]):
                return True

            crosses = (y1 > y) != (y2 > y)
            if crosses:
                x_intersect = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                if x < x_intersect:
                    inside = not inside

        return inside

    @classmethod
    def _convex_hull(cls, points: list[list[float]]) -> list[list[float]]:
        unique = sorted(set((p[0], p[1]) for p in points))
        if len(unique) <= 1:
            return [list(p) for p in unique]

        def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower = []
        for point in unique:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)

        upper = []
        for point in reversed(unique):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)

        hull = lower[:-1] + upper[:-1]
        return [[float(x), float(y)] for x, y in hull]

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
            .replace("computational-geometry", "computational geometry")
            .replace("point-to-line", "point line")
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
    def _extract_point_list(raw: str) -> list[list[float]]:
        if "points" in raw.lower():
            body = raw[raw.lower().find("points") + len("points") :]
        else:
            body = raw

        return ComputationalGeometryExpert._parse_point_list(body)

    @staticmethod
    def _extract_point_list_after(raw: str, phrase: str) -> list[list[float]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find point list phrase: {phrase}")
        body = raw[idx + len(phrase) :]
        return ComputationalGeometryExpert._parse_point_list(body)

    @staticmethod
    def _parse_point_list(body: str) -> list[list[float]]:
        chunks = [chunk.strip() for chunk in body.split(";") if chunk.strip()]
        points = []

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
            "computational geometry": "computational_geometry",
            "orientation": "orientation_test",
            "segment intersection": "segment_intersection",
            "line equation": "line_equation",
            "polygon area": "shoelace_formula",
            "shoelace": "shoelace_formula",
            "point in polygon": "point_in_polygon",
            "convex hull": "convex_hull",
            "bounding box": "bounding_box",
            "closest pair": "closest_pair",
            "barycentric": "barycentric_coordinates",
            "circle": "circle_geometry",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "computational_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

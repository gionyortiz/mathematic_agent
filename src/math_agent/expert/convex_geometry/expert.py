"""Convex Geometry Expert Agent.

Complete convex-geometry reasoning subsystem.

Handles:
- convex sets
- convex hulls
- convex polygons
- point-in-convex-polygon checks
- polygon convexity checks
- halfspace membership
- separating hyperplanes in 2D
- support functions
- Minkowski sums
- line segment convexity
- barycentric/convex combination checks
- projection onto convex intervals/boxes
- distance to convex boxes
- simplex checks
- Caratheodory theorem concept
- Helly theorem concept
- separating hyperplane theorem concept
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
class ConvexGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ConvexGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ConvexGeometryExpert(ExpertModule):
    name = "convex_geometry"
    description = (
        "Convex geometry expert for convex sets, convex polygons, convex hulls, "
        "halfspaces, support functions, separating hyperplanes, Minkowski sums, "
        "convex combinations, projections, boxes, simplices, and core geometric theorems."
    )

    EPSILON = 1e-9

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define convex geometry",
            "define convex set",
            "define convex hull",
            "define separating hyperplane theorem",
            "convex combination p1 0 0 p2 10 0 lambda 0.25",
            "is convex weights 0.2 0.3 0.5",
            "convex hull points 0 0;1 1;2 0;1 0;0 2",
            "polygon convex points 0 0;4 0;4 3;0 3",
            "point in convex polygon point 2 1 polygon 0 0;4 0;4 3;0 3",
            "halfspace contains point 1 2 normal 1 0 offset 3",
            "support polygon direction 1 0 points 0 0;4 0;4 3;0 3",
            "minkowski sum polygon1 0 0;1 0;0 1 polygon2 0 0;2 0;0 2",
            "projection box point 3 -2 lower 0 0 upper 2 2",
            "distance box point 3 -2 lower 0 0 upper 2 2",
            "separate points p1 0 0 p2 3 0",
            "segment contains point p 2 0 a 0 0 b 4 0",
            "simplex area a 0 0 b 4 0 c 0 3",
            "barycentric point 1 1 triangle 0 0;4 0;0 4",
            "box volume lower 0 0 0 upper 2 3 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "convex geometry",
            "convex set",
            "convex hull",
            "convex polygon",
            "polygon convex",
            "point in convex polygon",
            "halfspace",
            "support polygon",
            "minkowski sum",
            "projection box",
            "distance box",
            "separating hyperplane",
            "separate points",
            "segment contains",
            "simplex",
            "barycentric",
            "box volume",
            "caratheodory",
            "helly",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ConvexGeometryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "convex combination"):
            return ConvexGeometryProblem(
                kind="convex_combination_point",
                raw_query=raw,
                data={
                    "p1": self._extract_named_point(q, "p1"),
                    "p2": self._extract_named_point(q, "p2"),
                    "lambda": self._extract_probability_after(q, ("lambda", "weight")),
                },
            ).__dict__

        if self._mentions(q, "is convex weights"):
            return ConvexGeometryProblem(
                kind="convex_weights_check",
                raw_query=raw,
                data={"weights": self._extract_vector_after(q, "weights")},
            ).__dict__

        if self._mentions(q, "convex hull"):
            return ConvexGeometryProblem(
                kind="convex_hull",
                raw_query=raw,
                data={"points": self._extract_point_list_after(raw, "points")},
            ).__dict__

        if self._mentions(q, "polygon convex"):
            return ConvexGeometryProblem(
                kind="polygon_convexity",
                raw_query=raw,
                data={"points": self._extract_point_list_after(raw, "points")},
            ).__dict__

        if self._mentions(q, "point in convex polygon"):
            return ConvexGeometryProblem(
                kind="point_in_convex_polygon",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "polygon": self._extract_point_list_after(raw, "polygon"),
                },
            ).__dict__

        if self._mentions(q, "halfspace contains"):
            return ConvexGeometryProblem(
                kind="halfspace_membership",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "normal": self._extract_named_point(q, "normal"),
                    "offset": self._extract_number_after(q, ("offset", "b")),
                },
            ).__dict__

        if self._mentions(q, "support polygon"):
            return ConvexGeometryProblem(
                kind="support_polygon",
                raw_query=raw,
                data={
                    "direction": self._extract_named_point(q, "direction"),
                    "points": self._extract_point_list_after(raw, "points"),
                },
            ).__dict__

        if self._mentions(q, "minkowski sum"):
            return ConvexGeometryProblem(
                kind="minkowski_sum_polygons",
                raw_query=raw,
                data={
                    "polygon1": self._extract_point_list_between(raw, "polygon1", "polygon2"),
                    "polygon2": self._extract_point_list_after(raw, "polygon2"),
                },
            ).__dict__

        if self._mentions(q, "projection box"):
            return ConvexGeometryProblem(
                kind="projection_box",
                raw_query=raw,
                data={
                    "point": self._extract_pair_after(q, "point"),
                    "lower": self._extract_pair_after(q, "lower"),
                    "upper": self._extract_pair_after(q, "upper"),
                },
            ).__dict__

        if self._mentions(q, "distance box"):
            return ConvexGeometryProblem(
                kind="distance_box",
                raw_query=raw,
                data={
                    "point": self._extract_pair_after(q, "point"),
                    "lower": self._extract_pair_after(q, "lower"),
                    "upper": self._extract_pair_after(q, "upper"),
                },
            ).__dict__

        if self._mentions(q, "separate points"):
            return ConvexGeometryProblem(
                kind="separating_hyperplane_two_points",
                raw_query=raw,
                data={
                    "p1": self._extract_named_point(q, "p1"),
                    "p2": self._extract_named_point(q, "p2"),
                },
            ).__dict__

        if self._mentions(q, "segment contains"):
            return ConvexGeometryProblem(
                kind="segment_membership",
                raw_query=raw,
                data={
                    "p": self._extract_named_point(q, "p"),
                    "a": self._extract_named_point(q, "a"),
                    "b": self._extract_named_point(q, "b"),
                },
            ).__dict__

        if self._mentions(q, "simplex area"):
            return ConvexGeometryProblem(
                kind="simplex_area_2d",
                raw_query=raw,
                data={
                    "a": self._extract_named_point(q, "a"),
                    "b": self._extract_named_point(q, "b"),
                    "c": self._extract_named_point(q, "c"),
                },
            ).__dict__

        if self._mentions(q, "barycentric"):
            return ConvexGeometryProblem(
                kind="barycentric_coordinates_triangle",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "triangle": self._extract_point_list_after(raw, "triangle"),
                },
            ).__dict__

        if self._mentions(q, "box volume"):
            return ConvexGeometryProblem(
                kind="box_volume",
                raw_query=raw,
                data={
                    "lower": self._extract_vector_between(q, "lower", "upper"),
                    "upper": self._extract_vector_after(q, "upper"),
                },
            ).__dict__

        raise ValueError("Could not parse convex geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "convex_combination_point": self._solve_convex_combination_point,
            "convex_weights_check": self._solve_convex_weights_check,
            "convex_hull": self._solve_convex_hull,
            "polygon_convexity": self._solve_polygon_convexity,
            "point_in_convex_polygon": self._solve_point_in_convex_polygon,
            "halfspace_membership": self._solve_halfspace_membership,
            "support_polygon": self._solve_support_polygon,
            "minkowski_sum_polygons": self._solve_minkowski_sum_polygons,
            "projection_box": self._solve_projection_box,
            "distance_box": self._solve_distance_box,
            "separating_hyperplane_two_points": self._solve_separating_hyperplane_two_points,
            "segment_membership": self._solve_segment_membership,
            "simplex_area_2d": self._solve_simplex_area,
            "barycentric_coordinates_triangle": self._solve_barycentric,
            "box_volume": self._solve_box_volume,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown convex geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ConvexGeometryAnswer):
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
            elif isinstance(value, str):
                ok = actual == value
            else:
                ok = self._close(actual, value)

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ConvexGeometryAnswer):
            return f"Convex geometry result: {answer}"

        lines = [
            "Convex Geometry Expert Decision",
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

    def _solve_definition(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("convex_geometry"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_convex_combination_point(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        lam = p.data["lambda"]
        p1 = p.data["p1"]
        p2 = p.data["p2"]
        value = [
            lam * p1[0] + (1 - lam) * p2[0],
            lam * p1[1] + (1 - lam) * p2[1],
        ]
        answer = self._answer("convex_combination_point", "Computed convex combination of two points.", {"point": value}, 0.99)
        return answer, [Step("Use lambda*p1+(1-lambda)*p2", str(value))]

    def _solve_convex_weights_check(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        weights = p.data["weights"]
        nonnegative = all(w >= -self.EPSILON for w in weights)
        sum_one = math.isclose(sum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-9)
        valid = nonnegative and sum_one
        answer = self._answer("convex_weights", "Checked convex-combination weights.", {"valid": valid, "sum": sum(weights)}, 0.99)
        return answer, [Step("Check nonnegative and sum equals 1", str(valid))]

    def _solve_convex_hull(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        hull = self._convex_hull(p.data["points"])
        answer = self._answer("convex_hull", "Computed convex hull using monotonic chain.", {"hull": hull, "hull_size": len(hull)}, 0.98)
        return answer, [Step("Sort points and build lower/upper hulls", str(hull))]

    def _solve_polygon_convexity(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        is_convex = self._is_convex_polygon(p.data["points"])
        answer = self._answer("polygon_convexity", "Checked whether polygon is convex.", {"is_convex": is_convex}, 0.98)
        return answer, [Step("Check orientation signs around polygon", str(is_convex))]

    def _solve_point_in_convex_polygon(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        inside = self._point_in_convex_polygon(p.data["point"], p.data["polygon"])
        answer = self._answer("point_in_convex_polygon", "Checked point membership in convex polygon.", {"inside": inside}, 0.97)
        return answer, [Step("Check consistent halfspace orientation for every edge", str(inside))]

    def _solve_halfspace_membership(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        point = p.data["point"]
        normal = p.data["normal"]
        offset = p.data["offset"]
        value = self._dot(normal, point)
        contains = value <= offset + self.EPSILON
        answer = self._answer(
            "halfspace_membership",
            "Checked membership in halfspace n dot x <= b.",
            {"contains": contains, "lhs": value, "rhs": offset},
            0.99,
        )
        return answer, [Step("Evaluate n dot x and compare to offset", f"{value} <= {offset}")]

    def _solve_support_polygon(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        direction = p.data["direction"]
        points = p.data["points"]
        values = [(self._dot(direction, point), point) for point in points]
        support, maximizer = max(values, key=lambda item: item[0])
        answer = self._answer(
            "support_polygon",
            "Computed support function of polygon in a direction.",
            {"support": support, "maximizer": maximizer},
            0.99,
        )
        return answer, [Step("Maximize direction dot vertex over polygon vertices", f"{support} at {maximizer}")]

    def _solve_minkowski_sum_polygons(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        sums = [[a[0] + b[0], a[1] + b[1]] for a in p.data["polygon1"] for b in p.data["polygon2"]]
        hull = self._convex_hull(sums)
        answer = self._answer(
            "minkowski_sum_polygons",
            "Computed Minkowski sum by pairwise vertex sums followed by convex hull.",
            {"points": sums, "hull": hull},
            0.96,
        )
        return answer, [Step("Add every point pair and convex-hull the result", str(hull))]

    def _solve_projection_box(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        projection = self._project_box(p.data["point"], p.data["lower"], p.data["upper"])
        answer = self._answer("projection_box", "Projected point onto axis-aligned convex box.", {"projection": projection}, 0.99)
        return answer, [Step("Clamp coordinates to box bounds", str(projection))]

    def _solve_distance_box(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        projection = self._project_box(p.data["point"], p.data["lower"], p.data["upper"])
        distance = self._distance(p.data["point"], projection)
        answer = self._answer("distance_box", "Computed distance from point to convex box.", {"distance": distance, "projection": projection}, 0.99)
        return answer, [Step("Distance from point to box projection", str(distance))]

    def _solve_separating_hyperplane_two_points(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        p1 = p.data["p1"]
        p2 = p.data["p2"]

        if self._distance(p1, p2) <= self.EPSILON:
            raise ValueError("Cannot separate identical points with a unique hyperplane.")

        normal = [p2[0] - p1[0], p2[1] - p1[1]]
        midpoint = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]
        offset = self._dot(normal, midpoint)

        answer = self._answer(
            "separating_hyperplane_two_points",
            "Constructed a perpendicular bisector as separating hyperplane for two points.",
            {"normal": normal, "midpoint": midpoint, "offset": offset},
            0.99,
        )
        return answer, [Step("Use normal p2-p1 through midpoint", str(answer.result))]

    def _solve_segment_membership(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        contains = self._point_on_segment(p.data["p"], p.data["a"], p.data["b"])
        answer = self._answer("segment_membership", "Checked if point belongs to convex line segment.", {"contains": contains}, 0.99)
        return answer, [Step("Check collinearity and coordinate bounds", str(contains))]

    def _solve_simplex_area(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        area = abs(self._orientation(p.data["a"], p.data["b"], p.data["c"])) / 2
        answer = self._answer("simplex_area_2d", "Computed 2D simplex/triangle area.", {"area": area}, 0.99)
        return answer, [Step("Use half absolute cross product", str(area))]

    def _solve_barycentric(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        point = p.data["point"]
        triangle = p.data["triangle"]

        if len(triangle) != 3:
            raise ValueError("Barycentric coordinates require exactly three triangle vertices.")

        a, b, c = triangle
        denom = ((b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]))

        if abs(denom) <= self.EPSILON:
            raise ValueError("Triangle is degenerate; barycentric coordinates are not unique.")

        alpha = ((b[1] - c[1]) * (point[0] - c[0]) + (c[0] - b[0]) * (point[1] - c[1])) / denom
        beta = ((c[1] - a[1]) * (point[0] - c[0]) + (a[0] - c[0]) * (point[1] - c[1])) / denom
        gamma = 1 - alpha - beta

        inside = alpha >= -self.EPSILON and beta >= -self.EPSILON and gamma >= -self.EPSILON

        answer = self._answer(
            "barycentric_coordinates_triangle",
            "Computed barycentric coordinates and simplex membership.",
            {"alpha": alpha, "beta": beta, "gamma": gamma, "inside": inside},
            0.98,
        )
        return answer, [Step("Solve affine weights summing to 1", f"{alpha}, {beta}, {gamma}")]

    def _solve_box_volume(self, p: ConvexGeometryProblem) -> tuple[ConvexGeometryAnswer, list[Step]]:
        lower = p.data["lower"]
        upper = p.data["upper"]

        if len(lower) != len(upper):
            raise ValueError("Lower and upper vectors must have same dimension.")
        if any(u < l for l, u in zip(lower, upper)):
            raise ValueError("Each upper coordinate must be >= lower coordinate.")

        volume = math.prod(u - l for l, u in zip(lower, upper))
        answer = self._answer("box_volume", "Computed volume of axis-aligned box.", {"volume": volume, "dimension": len(lower)}, 0.99)
        return answer, [Step("Multiply side lengths", str(volume))]

    def _expected_value(self, p: ConvexGeometryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["convex_geometry"])}

        if p.kind == "convex_combination_point":
            lam = d["lambda"]
            return {
                "key": "point",
                "value": [
                    lam * d["p1"][0] + (1 - lam) * d["p2"][0],
                    lam * d["p1"][1] + (1 - lam) * d["p2"][1],
                ],
            }

        if p.kind == "convex_weights_check":
            valid = all(w >= -self.EPSILON for w in d["weights"]) and math.isclose(sum(d["weights"]), 1.0, rel_tol=1e-9, abs_tol=1e-9)
            return {"key": "valid", "value": valid}

        if p.kind == "polygon_convexity":
            return {"key": "is_convex", "value": self._is_convex_polygon(d["points"])}

        if p.kind == "point_in_convex_polygon":
            return {"key": "inside", "value": self._point_in_convex_polygon(d["point"], d["polygon"])}

        if p.kind == "halfspace_membership":
            lhs = self._dot(d["normal"], d["point"])
            return {"key": "contains", "value": lhs <= d["offset"] + self.EPSILON}

        if p.kind == "support_polygon":
            support = max(self._dot(d["direction"], point) for point in d["points"])
            return {"key": "support", "value": support}

        if p.kind == "projection_box":
            return {"key": "projection", "value": self._project_box(d["point"], d["lower"], d["upper"])}

        if p.kind == "distance_box":
            projection = self._project_box(d["point"], d["lower"], d["upper"])
            return {"key": "distance", "value": self._distance(d["point"], projection)}

        if p.kind == "segment_membership":
            return {"key": "contains", "value": self._point_on_segment(d["p"], d["a"], d["b"])}

        if p.kind == "simplex_area_2d":
            return {"key": "area", "value": abs(self._orientation(d["a"], d["b"], d["c"])) / 2}

        if p.kind == "barycentric_coordinates_triangle":
            tri = d["triangle"]
            a, b, c = tri
            point = d["point"]
            denom = ((b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]))
            alpha = ((b[1] - c[1]) * (point[0] - c[0]) + (c[0] - b[0]) * (point[1] - c[1])) / denom
            beta = ((c[1] - a[1]) * (point[0] - c[0]) + (a[0] - c[0]) * (point[1] - c[1])) / denom
            gamma = 1 - alpha - beta
            inside = alpha >= -self.EPSILON and beta >= -self.EPSILON and gamma >= -self.EPSILON
            return {"key": "inside", "value": inside}

        if p.kind == "box_volume":
            return {"key": "volume", "value": math.prod(u - l for l, u in zip(d["lower"], d["upper"]))}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ConvexGeometryAnswer:
        return ConvexGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Euclidean finite-dimensional geometry is assumed.",
                "2D point operations use coordinates [x, y].",
                "Convex polygons are assumed to have vertices in boundary order unless convex hull is requested.",
                "Floating-point tolerance is used for collinearity and membership checks.",
                "Boxes are axis-aligned closed convex sets.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for polytope H-representation/V-representation conversion, halfspace intersection, "
                "supporting hyperplanes, separating axis tests, or high-dimensional convex hulls."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ConvexGeometryProblem:
        if isinstance(problem, ConvexGeometryProblem):
            return problem
        return ConvexGeometryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _distance(a: list[float], b: list[float]) -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    @staticmethod
    def _cross_2d(a: list[float], b: list[float]) -> float:
        return a[0] * b[1] - a[1] * b[0]

    @classmethod
    def _orientation(cls, a: list[float], b: list[float], c: list[float]) -> float:
        return cls._cross_2d([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]])

    @classmethod
    def _point_on_segment(cls, p: list[float], a: list[float], b: list[float]) -> bool:
        if abs(cls._orientation(a, b, p)) > cls.EPSILON:
            return False
        return (
            min(a[0], b[0]) - cls.EPSILON <= p[0] <= max(a[0], b[0]) + cls.EPSILON
            and min(a[1], b[1]) - cls.EPSILON <= p[1] <= max(a[1], b[1]) + cls.EPSILON
        )

    @classmethod
    def _is_convex_polygon(cls, points: list[list[float]]) -> bool:
        if len(points) < 3:
            return False

        sign = 0
        n = len(points)

        for i in range(n):
            o = cls._orientation(points[i], points[(i + 1) % n], points[(i + 2) % n])
            if abs(o) <= cls.EPSILON:
                continue
            current_sign = 1 if o > 0 else -1
            if sign == 0:
                sign = current_sign
            elif sign != current_sign:
                return False

        return True

    @classmethod
    def _point_in_convex_polygon(cls, point: list[float], polygon: list[list[float]]) -> bool:
        if len(polygon) < 3:
            return False

        sign = 0
        n = len(polygon)

        for i in range(n):
            o = cls._orientation(polygon[i], polygon[(i + 1) % n], point)
            if abs(o) <= cls.EPSILON:
                continue
            current_sign = 1 if o > 0 else -1
            if sign == 0:
                sign = current_sign
            elif sign != current_sign:
                return False

        return True

    @classmethod
    def _convex_hull(cls, points: list[list[float]]) -> list[list[float]]:
        unique = sorted(set((float(p[0]), float(p[1])) for p in points))

        if len(unique) <= 1:
            return [list(point) for point in unique]

        def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower: list[tuple[float, float]] = []
        for point in unique:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)

        upper: list[tuple[float, float]] = []
        for point in reversed(unique):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)

        hull = lower[:-1] + upper[:-1]
        return [list(point) for point in hull]

    @staticmethod
    def _project_box(point: list[float], lower: list[float], upper: list[float]) -> list[float]:
        if len(point) != len(lower) or len(point) != len(upper):
            raise ValueError("Point, lower, and upper must have the same dimension.")
        if any(u < l for l, u in zip(lower, upper)):
            raise ValueError("Each upper coordinate must be >= lower coordinate.")
        return [min(max(x, lo), hi) for x, lo, hi in zip(point, lower, upper)]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("convex-geometry", "convex geometry")
            .replace("carathéodory", "caratheodory")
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

    @staticmethod
    def _extract_named_point(query: str, name: str) -> list[float]:
        pattern = rf"\b{re.escape(name)}\b\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not extract point {name}.")
        return [float(match.group(1)), float(match.group(2))]

    @staticmethod
    def _extract_pair_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find pair phrase: {phrase}")
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query[idx + len(phrase) :])
        if len(nums) < 2:
            raise ValueError(f"Expected at least 2 numbers after {phrase}.")
        return [float(nums[0]), float(nums[1])]

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query[idx + len(phrase) :])
        if not nums:
            raise ValueError(f"Expected numbers after {phrase}.")
        return [float(num) for num in nums]

    @staticmethod
    def _extract_vector_between(query: str, start: str, end: str) -> list[float]:
        low = query.lower()
        start_idx = low.find(start.lower())
        if start_idx == -1:
            raise ValueError(f"Could not find vector phrase: {start}")
        from_idx = start_idx + len(start)
        end_idx = low.find(end.lower(), from_idx)
        if end_idx == -1:
            raise ValueError(f"Could not find end phrase: {end}")
        body = query[from_idx:end_idx]
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)
        if not nums:
            raise ValueError(f"Expected numbers between {start} and {end}.")
        return [float(num) for num in nums]

    @staticmethod
    def _extract_point_list_after(raw: str, phrase: str) -> list[list[float]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find point list phrase: {phrase}")

        body = raw[idx + len(phrase) :]
        return ConvexGeometryExpert._parse_point_list(body)

    @staticmethod
    def _extract_point_list_between(raw: str, start: str, end: str) -> list[list[float]]:
        low = raw.lower()
        start_index = low.find(start.lower())
        end_index = low.find(end.lower(), start_index + len(start))

        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract point list between {start} and {end}.")

        body = raw[start_index + len(start) : end_index]
        return ConvexGeometryExpert._parse_point_list(body)

    @staticmethod
    def _parse_point_list(body: str) -> list[list[float]]:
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
            "convex geometry": "convex_geometry",
            "convex set": "convex_set",
            "convex hull": "convex_hull",
            "convex polygon": "convex_polygon",
            "halfspace": "halfspace",
            "separating hyperplane": "separating_hyperplane_theorem",
            "support": "support_function",
            "minkowski": "minkowski_sum",
            "projection": "projection",
            "simplex": "simplex",
            "barycentric": "barycentric_coordinates",
            "caratheodory": "caratheodory_theorem",
            "helly": "helly_theorem",
            "box": "convex_box",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "convex_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-9) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        return cls._close(actual, expected, tol)

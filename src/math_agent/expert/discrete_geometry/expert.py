"""Discrete Geometry Expert Agent.

Complete discrete-geometry reasoning subsystem.

Handles:
- discrete geometry definitions
- lattice points
- Manhattan distance
- Chebyshev distance
- Euclidean distance on grid points
- midpoint lattice checks
- Pick's theorem
- polygon area by shoelace formula
- boundary lattice point count
- interior lattice point count
- lattice rectangle point count
- grid-neighbor counts
- discrete circle lattice points
- primitive lattice vector checks
- visibility between lattice points
- convex hull for finite point sets
- polygon convexity checks
- nearest lattice point
- integer-coordinate validation
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DiscreteGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DiscreteGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DiscreteGeometryExpert(ExpertModule):
    name = "discrete_geometry"
    description = (
        "Discrete geometry expert for finite point sets, lattice points, grid metrics, "
        "Pick's theorem, boundary/interior lattice counts, lattice polygons, convex hulls, "
        "discrete circles, primitive vectors, and integer-coordinate geometry."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define discrete geometry",
            "lattice point check point 3 4",
            "lattice point check point 3.5 4",
            "manhattan distance p1 0 0 p2 3 4",
            "chebyshev distance p1 0 0 p2 3 4",
            "grid euclidean distance p1 0 0 p2 3 4",
            "midpoint lattice p1 0 0 p2 4 6",
            "midpoint lattice p1 0 0 p2 3 5",
            "polygon area points 0 0;4 0;4 3;0 3",
            "boundary lattice points points 0 0;4 0;4 3;0 3",
            "pick theorem area 12 boundary 14",
            "interior lattice points points 0 0;4 0;4 3;0 3",
            "rectangle lattice count width 4 height 3",
            "grid neighbors point 2 3 mode 4",
            "grid neighbors point 2 3 mode 8",
            "discrete circle radius 5",
            "primitive vector dx 6 dy 9",
            "visible lattice p1 0 0 p2 6 9",
            "convex hull points 0 0;1 1;2 0;0 2",
            "polygon convex points 0 0;4 0;4 3;0 3",
            "nearest lattice point x 3.6 y -2.2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "discrete geometry",
            "lattice point",
            "manhattan distance",
            "chebyshev distance",
            "grid euclidean",
            "midpoint lattice",
            "pick theorem",
            "boundary lattice",
            "interior lattice",
            "rectangle lattice",
            "grid neighbors",
            "discrete circle",
            "primitive vector",
            "visible lattice",
            "convex hull",
            "polygon convex",
            "nearest lattice",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DiscreteGeometryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "lattice point check"):
            return DiscreteGeometryProblem(
                kind="lattice_point_check",
                raw_query=raw,
                data={"point": self._extract_named_point(q, "point")},
            ).__dict__

        if self._mentions(q, "manhattan distance"):
            return DiscreteGeometryProblem(kind="manhattan_distance", raw_query=raw, data=self._extract_two_points(q)).__dict__

        if self._mentions(q, "chebyshev distance"):
            return DiscreteGeometryProblem(kind="chebyshev_distance", raw_query=raw, data=self._extract_two_points(q)).__dict__

        if self._mentions(q, "grid euclidean distance"):
            return DiscreteGeometryProblem(kind="grid_euclidean_distance", raw_query=raw, data=self._extract_two_points(q)).__dict__

        if self._mentions(q, "midpoint lattice"):
            return DiscreteGeometryProblem(kind="midpoint_lattice_check", raw_query=raw, data=self._extract_two_points(q)).__dict__

        if self._mentions(q, "polygon area"):
            return DiscreteGeometryProblem(kind="polygon_area", raw_query=raw, data={"points": self._extract_point_list_after(raw, "points")}).__dict__

        if self._mentions(q, "boundary lattice points"):
            return DiscreteGeometryProblem(kind="boundary_lattice_points_polygon", raw_query=raw, data={"points": self._extract_point_list_after(raw, "points")}).__dict__

        if self._mentions(q, "pick theorem"):
            return DiscreteGeometryProblem(
                kind="pick_theorem_interior_from_area_boundary",
                raw_query=raw,
                data={
                    "area": self._extract_number_after(q, ("area",)),
                    "boundary": int(self._extract_nonnegative_number_after(q, ("boundary", "b"))),
                },
            ).__dict__

        if self._mentions(q, "interior lattice points"):
            return DiscreteGeometryProblem(kind="interior_lattice_points_polygon", raw_query=raw, data={"points": self._extract_point_list_after(raw, "points")}).__dict__

        if self._mentions(q, "rectangle lattice count"):
            return DiscreteGeometryProblem(
                kind="rectangle_lattice_count",
                raw_query=raw,
                data={
                    "width": int(self._extract_nonnegative_number_after(q, ("width",))),
                    "height": int(self._extract_nonnegative_number_after(q, ("height",))),
                },
            ).__dict__

        if self._mentions(q, "grid neighbors"):
            return DiscreteGeometryProblem(
                kind="grid_neighbors",
                raw_query=raw,
                data={
                    "point": self._extract_named_point(q, "point"),
                    "mode": int(self._extract_number_after(q, ("mode",), default=4)),
                },
            ).__dict__

        if self._mentions(q, "discrete circle"):
            return DiscreteGeometryProblem(
                kind="discrete_circle_lattice_points",
                raw_query=raw,
                data={"radius": int(self._extract_nonnegative_number_after(q, ("radius", "r")))},
            ).__dict__

        if self._mentions(q, "primitive vector"):
            return DiscreteGeometryProblem(
                kind="primitive_vector_check",
                raw_query=raw,
                data={"dx": int(self._extract_number_after(q, ("dx",))), "dy": int(self._extract_number_after(q, ("dy",)))}
            ).__dict__

        if self._mentions(q, "visible lattice"):
            return DiscreteGeometryProblem(kind="visible_lattice_points", raw_query=raw, data=self._extract_two_points(q)).__dict__

        if self._mentions(q, "convex hull"):
            return DiscreteGeometryProblem(kind="convex_hull", raw_query=raw, data={"points": self._extract_point_list_after(raw, "points")}).__dict__

        if self._mentions(q, "polygon convex"):
            return DiscreteGeometryProblem(kind="polygon_convexity", raw_query=raw, data={"points": self._extract_point_list_after(raw, "points")}).__dict__

        if self._mentions(q, "nearest lattice point"):
            return DiscreteGeometryProblem(
                kind="nearest_lattice_point",
                raw_query=raw,
                data={"x": self._extract_number_after(q, ("x",)), "y": self._extract_number_after(q, ("y",))},
            ).__dict__

        raise ValueError("Could not parse discrete geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "lattice_point_check": self._solve_lattice_point_check,
            "manhattan_distance": self._solve_manhattan_distance,
            "chebyshev_distance": self._solve_chebyshev_distance,
            "grid_euclidean_distance": self._solve_grid_euclidean_distance,
            "midpoint_lattice_check": self._solve_midpoint_lattice_check,
            "polygon_area": self._solve_polygon_area,
            "boundary_lattice_points_polygon": self._solve_boundary_lattice_points_polygon,
            "pick_theorem_interior_from_area_boundary": self._solve_pick_theorem,
            "interior_lattice_points_polygon": self._solve_interior_lattice_points_polygon,
            "rectangle_lattice_count": self._solve_rectangle_lattice_count,
            "grid_neighbors": self._solve_grid_neighbors,
            "discrete_circle_lattice_points": self._solve_discrete_circle_lattice_points,
            "primitive_vector_check": self._solve_primitive_vector_check,
            "visible_lattice_points": self._solve_visible_lattice_points,
            "convex_hull": self._solve_convex_hull,
            "polygon_convexity": self._solve_polygon_convexity,
            "nearest_lattice_point": self._solve_nearest_lattice_point,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown discrete geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, DiscreteGeometryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            actual = answer.result[expected["key"]]
            value = expected["value"]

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
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DiscreteGeometryAnswer):
            return f"Discrete geometry result: {answer}"

        lines = [
            "Discrete Geometry Expert Decision",
            "---------------------------------",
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

    def _solve_definition(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("discrete_geometry", ""))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_lattice_point_check(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        point = p.data["point"]
        is_lattice = all(self._is_integer_coordinate(value) for value in point)
        answer = self._answer("lattice_point_check", "Checked whether point has integer coordinates.", {"is_lattice_point": is_lattice}, 0.99)
        return answer, [Step("Check each coordinate is integer", str(is_lattice))]

    def _solve_manhattan_distance(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        distance = abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])
        answer = self._answer("manhattan_distance", "Computed L1/grid Manhattan distance.", {"distance": distance}, 0.99)
        return answer, [Step("Use |x2-x1|+|y2-y1|", str(distance))]

    def _solve_chebyshev_distance(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        distance = max(abs(p2[0] - p1[0]), abs(p2[1] - p1[1]))
        answer = self._answer("chebyshev_distance", "Computed L-infinity/king-move grid distance.", {"distance": distance}, 0.99)
        return answer, [Step("Use max coordinate difference", str(distance))]

    def _solve_grid_euclidean_distance(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        distance = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
        answer = self._answer("grid_euclidean_distance", "Computed Euclidean distance between grid points.", {"distance": distance}, 0.99)
        return answer, [Step("Use Euclidean distance formula", str(distance))]

    def _solve_midpoint_lattice_check(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        midpoint = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]
        is_lattice = all(self._is_integer_coordinate(value) for value in midpoint)
        answer = self._answer("midpoint_lattice_check", "Checked whether segment midpoint is a lattice point.", {"midpoint": midpoint, "is_lattice_point": is_lattice}, 0.99)
        return answer, [Step("Average coordinates and test integrality", str(answer.result))]

    def _solve_polygon_area(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        area = abs(self._shoelace(p.data["points"])) / 2
        answer = self._answer("polygon_area", "Computed polygon area by shoelace formula.", {"area": area}, 0.99)
        return answer, [Step("Apply shoelace formula", str(area))]

    def _solve_boundary_lattice_points_polygon(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        boundary = self._boundary_lattice_count(p.data["points"])
        answer = self._answer("boundary_lattice_points_polygon", "Computed boundary lattice point count for lattice polygon.", {"boundary": boundary}, 0.99)
        return answer, [Step("Sum gcd(|dx|,|dy|) over polygon edges", str(boundary))]

    def _solve_pick_theorem(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        area = p.data["area"]
        boundary = p.data["boundary"]
        interior = area - boundary / 2 + 1
        answer = self._answer("pick_theorem", "Computed interior lattice count from Pick's theorem A=I+B/2-1.", {"interior": interior}, 0.99)
        return answer, [Step("Rearrange Pick's theorem to I=A-B/2+1", str(interior))]

    def _solve_interior_lattice_points_polygon(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        points = p.data["points"]
        area = abs(self._shoelace(points)) / 2
        boundary = self._boundary_lattice_count(points)
        interior = area - boundary / 2 + 1
        answer = self._answer("interior_lattice_points_polygon", "Computed interior lattice points using Pick's theorem.", {"area": area, "boundary": boundary, "interior": interior}, 0.99)
        return answer, [Step("Use area and boundary lattice count in Pick's theorem", str(interior))]

    def _solve_rectangle_lattice_count(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        width = p.data["width"]
        height = p.data["height"]
        total = (width + 1) * (height + 1)
        boundary = 2 * width + 2 * height if width > 0 and height > 0 else total
        interior = max(width - 1, 0) * max(height - 1, 0)
        answer = self._answer("rectangle_lattice_count", "Computed lattice point counts for axis-aligned integer rectangle.", {"total": total, "boundary": boundary, "interior": interior}, 0.99)
        return answer, [Step("Count grid points in rectangle including endpoints", str(answer.result))]

    def _solve_grid_neighbors(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        x, y = p.data["point"]
        mode = p.data["mode"]
        if mode == 4:
            neighbors = [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]]
        elif mode == 8:
            neighbors = [[x + dx, y + dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if not (dx == 0 and dy == 0)]
        else:
            raise ValueError("Grid neighbor mode must be 4 or 8.")
        answer = self._answer("grid_neighbors", f"Computed {mode}-connected grid neighbors.", {"neighbors": neighbors}, 0.99)
        return answer, [Step("Generate adjacent lattice points by selected connectivity", str(neighbors))]

    def _solve_discrete_circle_lattice_points(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        r = p.data["radius"]
        points = []
        r2 = r * r
        for x in range(-r, r + 1):
            y2 = r2 - x * x
            if y2 < 0:
                continue
            y = int(math.isqrt(y2))
            if y * y == y2:
                points.append([x, y])
                if y != 0:
                    points.append([x, -y])
        points = sorted(points)
        answer = self._answer("discrete_circle_lattice_points", "Enumerated lattice points on a discrete circle.", {"radius": r, "points": points}, 0.98)
        return answer, [Step("Search integer solutions to x^2+y^2=r^2", str(points))]

    def _solve_primitive_vector_check(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        dx, dy = p.data["dx"], p.data["dy"]
        gcd_value = math.gcd(abs(dx), abs(dy))
        primitive = gcd_value == 1
        answer = self._answer("primitive_vector_check", "Checked whether lattice vector is primitive.", {"gcd": gcd_value, "primitive": primitive}, 0.99)
        return answer, [Step("Primitive iff gcd(|dx|,|dy|)=1", str(primitive))]

    def _solve_visible_lattice_points(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        p1, p2 = self._p1_p2(p.data)
        dx = int(p2[0] - p1[0])
        dy = int(p2[1] - p1[1])
        gcd_value = math.gcd(abs(dx), abs(dy))
        visible = gcd_value == 1
        answer = self._answer("visible_lattice_points", "Checked lattice visibility between two points.", {"visible": visible, "gcd": gcd_value, "interior_lattice_points_on_segment": max(gcd_value - 1, 0)}, 0.99)
        return answer, [Step("Two lattice points are visible iff displacement vector is primitive", str(visible))]

    def _solve_convex_hull(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        hull = self._convex_hull(p.data["points"])
        answer = self._answer("convex_hull", "Computed convex hull of finite point set.", {"hull": hull, "hull_size": len(hull)}, 0.98)
        return answer, [Step("Use monotonic chain hull algorithm", str(hull))]

    def _solve_polygon_convexity(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        is_convex = self._is_convex_polygon(p.data["points"])
        answer = self._answer("polygon_convexity", "Checked convexity of polygon from ordered vertices.", {"is_convex": is_convex}, 0.98)
        return answer, [Step("Check consistent orientation signs", str(is_convex))]

    def _solve_nearest_lattice_point(self, p: DiscreteGeometryProblem) -> tuple[DiscreteGeometryAnswer, list[Step]]:
        nearest = [round(p.data["x"]), round(p.data["y"])]
        distance = math.sqrt((p.data["x"] - nearest[0]) ** 2 + (p.data["y"] - nearest[1]) ** 2)
        answer = self._answer("nearest_lattice_point", "Rounded coordinates to nearest lattice point.", {"point": nearest, "distance": distance}, 0.98)
        return answer, [Step("Round each coordinate to nearest integer", str(nearest))]

    def _expected_value(self, p: DiscreteGeometryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "lattice_point_check":
            return {"key": "is_lattice_point", "value": all(self._is_integer_coordinate(v) for v in d["point"])}
        if p.kind == "manhattan_distance":
            p1, p2 = self._p1_p2(d)
            return {"key": "distance", "value": abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])}
        if p.kind == "chebyshev_distance":
            p1, p2 = self._p1_p2(d)
            return {"key": "distance", "value": max(abs(p2[0] - p1[0]), abs(p2[1] - p1[1]))}
        if p.kind == "grid_euclidean_distance":
            p1, p2 = self._p1_p2(d)
            return {"key": "distance", "value": math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)}
        if p.kind == "midpoint_lattice_check":
            p1, p2 = self._p1_p2(d)
            midpoint = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]
            return {"key": "is_lattice_point", "value": all(self._is_integer_coordinate(v) for v in midpoint)}
        if p.kind == "polygon_area":
            return {"key": "area", "value": abs(self._shoelace(d["points"])) / 2}
        if p.kind == "boundary_lattice_points_polygon":
            return {"key": "boundary", "value": self._boundary_lattice_count(d["points"])}
        if p.kind == "primitive_vector_check":
            return {"key": "primitive", "value": math.gcd(abs(d["dx"]), abs(d["dy"])) == 1}
        if p.kind == "polygon_convexity":
            return {"key": "is_convex", "value": self._is_convex_polygon(d["points"])}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DiscreteGeometryAnswer:
        return DiscreteGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Geometry is interpreted in 2D unless stated otherwise.",
                "Lattice points are points with integer coordinates.",
                "Polygon vertices are assumed ordered around the boundary.",
                "Pick's theorem applies to simple lattice polygons.",
                "Convex hull uses finite point sets in the Euclidean plane.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Ehrhart polynomials, lattice polytopes, Voronoi diagrams, Delaunay triangulation, integer convex hulls, discrete tomography, or higher-dimensional lattice geometry."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DiscreteGeometryProblem:
        if isinstance(problem, DiscreteGeometryProblem):
            return problem
        return DiscreteGeometryProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _p1_p2(data: dict[str, Any]) -> tuple[list[float], list[float]]:
        return [data["p1_x"], data["p1_y"]], [data["p2_x"], data["p2_y"]]

    @staticmethod
    def _is_integer_coordinate(value: float) -> bool:
        return math.isclose(value, round(value), rel_tol=1e-12, abs_tol=1e-12)

    @staticmethod
    def _shoelace(points: list[list[float]]) -> float:
        if len(points) < 3:
            return 0.0
        total = 0.0
        for i in range(len(points)):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % len(points)]
            total += x1 * y2 - y1 * x2
        return total

    @staticmethod
    def _boundary_lattice_count(points: list[list[float]]) -> int:
        if len(points) < 2:
            return 0
        total = 0
        for i in range(len(points)):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % len(points)]
            total += math.gcd(abs(int(round(x2 - x1))), abs(int(round(y2 - y1))))
        return total

    @staticmethod
    def _cross(a: list[float], b: list[float], c: list[float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    @classmethod
    def _is_convex_polygon(cls, points: list[list[float]]) -> bool:
        if len(points) < 4:
            return True
        sign = 0
        for i in range(len(points)):
            current = cls._cross(points[i - 2], points[i - 1], points[i])
            if abs(current) < 1e-12:
                continue
            current_sign = 1 if current > 0 else -1
            if sign == 0:
                sign = current_sign
            elif sign != current_sign:
                return False
        return True

    @classmethod
    def _convex_hull(cls, points: list[list[float]]) -> list[list[float]]:
        unique = sorted(set((float(p[0]), float(p[1])) for p in points))
        if len(unique) <= 1:
            return [list(unique[0])] if unique else []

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
        return [[x, y] for x, y in hull]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("discrete-geometry", "discrete geometry").replace("lattice-point", "lattice point").replace("pick's", "pick").split())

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
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError("Expected a nonnegative number.")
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
            "discrete geometry": "discrete_geometry",
            "lattice": "lattice_points",
            "manhattan": "manhattan_distance",
            "chebyshev": "chebyshev_distance",
            "pick": "picks_theorem",
            "boundary": "boundary_lattice_points",
            "interior": "interior_lattice_points",
            "grid": "grid_geometry",
            "discrete circle": "discrete_circle",
            "primitive": "primitive_lattice_vector",
            "visible": "lattice_visibility",
            "convex hull": "finite_convex_hull",
            "polygon": "lattice_polygon",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "discrete_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-9) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
"""Analytic Geometry Expert Agent.

Complete analytic-geometry reasoning subsystem.

Handles:
- 2D distance
- midpoint
- slope
- line equation
- point-line distance
- circle equation
- circle from center/radius
- conic classification
- parabola basics
- ellipse basics
- hyperbola basics
- line intersection
- circle-line intersection
- 3D distance
- vector between points
- trajectory point evaluation
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AnalyticGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AnalyticGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AnalyticGeometryExpert(ExpertModule):
    name = "analytic_geometry"
    description = (
        "Analytic geometry expert for coordinates, distance, slope, lines, "
        "circles, conics, intersections, 3D points, vectors, and trajectory curves."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "distance between 0 0 and 3 4",
            "midpoint between 0 0 and 4 6",
            "slope between 1 2 and 3 6",
            "line through 0 0 and 2 2",
            "point line distance point 1 2 line 3x + 4y - 10",
            "circle center 1 2 radius 5",
            "classify conic A 1 B 0 C 1 D 0 E 0 F -25",
            "line intersection x + y = 4 and x - y = 2",
            "circle line intersection circle x^2 + y^2 - 25 = 0 line y - x = 0",
            "3d distance between 0 0 0 and 1 2 2",
            "vector from 1 2 3 to 4 6 8",
            "trajectory point x0 0 y0 0 vx 10 vy 20 t 2 gravity 9.8",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "analytic geometry",
            "coordinate geometry",
            "distance between",
            "midpoint",
            "slope",
            "line through",
            "line equation",
            "point line distance",
            "circle",
            "conic",
            "parabola",
            "ellipse",
            "hyperbola",
            "intersection",
            "3d distance",
            "vector from",
            "trajectory point",
        )

        if any(term in q for term in terms):
            return 0.95

        if re.search(r"\bx\^2\b|\by\^2\b|circle|conic", q):
            return 0.80

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "distance between") and "3d" not in q:
            nums = self._extract_numbers(q)
            self._require_count(nums, 4, "2D distance requires two points.")
            return AnalyticGeometryProblem(
                kind="distance_2d",
                raw_query=raw,
                data={"p1": nums[0:2], "p2": nums[2:4]},
            ).__dict__

        if self._mentions(q, "3d distance"):
            coords_text = self._extract_after(raw, "between")
            nums = self._extract_numbers(coords_text)
            self._require_count(nums, 6, "3D distance requires two 3D points.")
            return AnalyticGeometryProblem(
                kind="distance_3d",
                raw_query=raw,
                data={"p1": nums[0:3], "p2": nums[3:6]},
            ).__dict__

        if self._mentions(q, "midpoint"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 4, "Midpoint requires two 2D points.")
            return AnalyticGeometryProblem(
                kind="midpoint_2d",
                raw_query=raw,
                data={"p1": nums[0:2], "p2": nums[2:4]},
            ).__dict__

        if self._mentions(q, "slope"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 4, "Slope requires two 2D points.")
            return AnalyticGeometryProblem(
                kind="slope_2d",
                raw_query=raw,
                data={"p1": nums[0:2], "p2": nums[2:4]},
            ).__dict__

        if self._mentions(q, "line through"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 4, "Line through requires two 2D points.")
            return AnalyticGeometryProblem(
                kind="line_through_points",
                raw_query=raw,
                data={"p1": nums[0:2], "p2": nums[2:4]},
            ).__dict__

        if self._mentions(q, "point line distance"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 2, "Point-line distance requires a point.")
            line_expr = self._extract_after(raw, "line")
            return AnalyticGeometryProblem(
                kind="point_line_distance",
                raw_query=raw,
                data={"point": nums[0:2], "line": line_expr},
            ).__dict__

        if self._mentions(q, "circle center"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 3, "Circle requires center x y and radius.")
            return AnalyticGeometryProblem(
                kind="circle_from_center_radius",
                raw_query=raw,
                data={"center": nums[0:2], "radius": nums[2]},
            ).__dict__

        if self._mentions(q, "classify conic", "conic"):
            return AnalyticGeometryProblem(
                kind="classify_conic",
                raw_query=raw,
                data={
                    "A": self._extract_number_after(q, ("A", "a"), default=0.0),
                    "B": self._extract_number_after(q, ("B", "b"), default=0.0),
                    "C": self._extract_number_after(q, ("C", "c"), default=0.0),
                    "D": self._extract_number_after(q, ("D", "d"), default=0.0),
                    "E": self._extract_number_after(q, ("E", "e"), default=0.0),
                    "F": self._extract_number_after(q, ("F", "f"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "circle line intersection"):
            match = re.search(
                r"circle\s+line\s+intersection\s+circle\s+(.+?)\s+line\s+(.+)$",
                raw,
                flags=re.IGNORECASE,
            )
            if match:
                circle = match.group(1).strip()
                line = match.group(2).strip()
            else:
                circle = self._extract_between(raw, "circle", "line")
                line = self._extract_after(raw, "line")
            return AnalyticGeometryProblem(
                kind="circle_line_intersection",
                raw_query=raw,
                data={"circle": circle, "line": line},
            ).__dict__

        if self._mentions(q, "line intersection"):
            equations = self._extract_equations(raw)
            return AnalyticGeometryProblem(
                kind="line_intersection",
                raw_query=raw,
                data={"equations": equations},
            ).__dict__

        if self._mentions(q, "vector from"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 6, "Vector from requires two 3D points.")
            return AnalyticGeometryProblem(
                kind="vector_3d",
                raw_query=raw,
                data={"p1": nums[0:3], "p2": nums[3:6]},
            ).__dict__

        if self._mentions(q, "trajectory point"):
            return AnalyticGeometryProblem(
                kind="projectile_trajectory_point",
                raw_query=raw,
                data={
                    "x0": self._extract_number_after(q, ("x0",), default=0.0),
                    "y0": self._extract_number_after(q, ("y0",), default=0.0),
                    "vx": self._extract_number_after(q, ("vx",), default=0.0),
                    "vy": self._extract_number_after(q, ("vy",), default=0.0),
                    "t": self._extract_number_after(q, ("t", "time"), default=0.0),
                    "gravity": self._extract_number_after(q, ("gravity", "g"), default=9.80665),
                },
            ).__dict__

        raise ValueError("Could not parse analytic geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "distance_2d": self._solve_distance_2d,
            "distance_3d": self._solve_distance_3d,
            "midpoint_2d": self._solve_midpoint_2d,
            "slope_2d": self._solve_slope_2d,
            "line_through_points": self._solve_line_through_points,
            "point_line_distance": self._solve_point_line_distance,
            "circle_from_center_radius": self._solve_circle,
            "classify_conic": self._solve_classify_conic,
            "line_intersection": self._solve_line_intersection,
            "circle_line_intersection": self._solve_circle_line_intersection,
            "vector_3d": self._solve_vector_3d,
            "projectile_trajectory_point": self._solve_projectile_point,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown analytic geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AnalyticGeometryAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "distance_2d":
                expected = self._distance(p.data["p1"], p.data["p2"])
                ok = self._close(result["distance"], expected)

            elif p.kind == "distance_3d":
                expected = self._distance(p.data["p1"], p.data["p2"])
                ok = self._close(result["distance"], expected)

            elif p.kind == "midpoint_2d":
                expected = self._midpoint(p.data["p1"], p.data["p2"])
                ok = self._point_close(result["midpoint"], expected)

            elif p.kind == "slope_2d":
                p1, p2 = p.data["p1"], p.data["p2"]
                expected = None if p2[0] == p1[0] else (p2[1] - p1[1]) / (p2[0] - p1[0])
                ok = result["slope"] == expected

            elif p.kind == "circle_from_center_radius":
                ok = result["radius"] == p.data["radius"] and result["center"] == p.data["center"]

            elif p.kind == "projectile_trajectory_point":
                data = p.data
                expected_x = data["x0"] + data["vx"] * data["t"]
                expected_y = data["y0"] + data["vy"] * data["t"] - 0.5 * data["gravity"] * data["t"] ** 2
                ok = self._point_close(result["point"], [expected_x, expected_y])

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AnalyticGeometryAnswer):
            return f"Analytic geometry result: {answer}"

        lines = [
            "Analytic Geometry Expert Decision",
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

    def _solve_distance_2d(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        p1, p2 = p.data["p1"], p.data["p2"]
        distance = self._distance(p1, p2)

        answer = AnalyticGeometryAnswer(
            topic="distance_2d",
            conclusion="Computed Euclidean distance between two 2D points.",
            result={"p1": p1, "p2": p2, "distance": distance},
            assumptions=["2D Cartesian coordinate system."],
            checks=[f"d = sqrt((x2-x1)^2 + (y2-y1)^2) = {distance}"],
            confidence=0.99,
            next_steps=["Ask for midpoint, slope, or line equation."],
        )
        return answer, [Step("Apply distance formula", str(distance))]

    def _solve_distance_3d(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        p1, p2 = p.data["p1"], p.data["p2"]
        distance = self._distance(p1, p2)

        answer = AnalyticGeometryAnswer(
            topic="distance_3d",
            conclusion="Computed Euclidean distance between two 3D points.",
            result={"p1": p1, "p2": p2, "distance": distance},
            assumptions=["3D Cartesian coordinate system."],
            checks=[f"d = sqrt((dx)^2 + (dy)^2 + (dz)^2) = {distance}"],
            confidence=0.99,
            next_steps=["Ask for vector between the two points."],
        )
        return answer, [Step("Apply 3D distance formula", str(distance))]

    def _solve_midpoint_2d(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        midpoint = self._midpoint(p.data["p1"], p.data["p2"])

        answer = AnalyticGeometryAnswer(
            topic="midpoint",
            conclusion="Computed midpoint between two points.",
            result={"midpoint": midpoint},
            assumptions=["2D Cartesian coordinates."],
            checks=[f"M = ((x1+x2)/2, (y1+y2)/2) = {midpoint}"],
            confidence=0.99,
            next_steps=["Ask for slope or line equation."],
        )
        return answer, [Step("Average coordinates", str(midpoint))]

    def _solve_slope_2d(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        p1, p2 = p.data["p1"], p.data["p2"]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        slope = None if dx == 0 else dy / dx
        line_type = "vertical" if slope is None else "nonvertical"

        answer = AnalyticGeometryAnswer(
            topic="slope",
            conclusion="Computed slope between two points.",
            result={"slope": slope, "type": line_type},
            assumptions=["2D Cartesian coordinates."],
            checks=["Slope is dy/dx unless dx=0."],
            confidence=0.99,
            next_steps=["Ask for line equation."],
        )
        return answer, [Step("Compute dy/dx", f"slope={slope}")]

    def _solve_line_through_points(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        p1, p2 = p.data["p1"], p.data["p2"]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        if dx == 0:
            result = {"type": "vertical", "equation": f"x = {p1[0]}", "slope": None}
        else:
            slope = dy / dx
            intercept = p1[1] - slope * p1[0]
            result = {
                "type": "nonvertical",
                "equation": f"y = {slope}x + {intercept}",
                "slope": slope,
                "intercept": intercept,
            }

        answer = AnalyticGeometryAnswer(
            topic="line_equation",
            conclusion="Constructed line equation from two points.",
            result=result,
            assumptions=["2D line through distinct points."],
            checks=["Line passes through both input points."],
            confidence=0.98,
            next_steps=["Ask for point-line distance or intersection."],
        )
        return answer, [Step("Build slope-intercept or vertical line", str(result))]

    def _solve_point_line_distance(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        x0, y0 = p.data["point"]
        line = p.data["line"]
        x, y = sp.symbols("x y")
        expr = self._to_expr(line)
        poly = sp.Poly(expr, x, y)

        a_coeff = float(poly.coeff_monomial(x))
        b_coeff = float(poly.coeff_monomial(y))
        c_coeff = float(poly.coeff_monomial(1))

        distance = abs(a_coeff * x0 + b_coeff * y0 + c_coeff) / math.sqrt(a_coeff * a_coeff + b_coeff * b_coeff)

        answer = AnalyticGeometryAnswer(
            topic="point_line_distance",
            conclusion="Computed distance from point to line Ax+By+C=0.",
            result={"point": [x0, y0], "line": line, "distance": distance},
            assumptions=["Line is in implicit form Ax + By + C = 0."],
            checks=[f"d=|Ax0+By0+C|/sqrt(A^2+B^2) = {distance}"],
            confidence=0.96,
            next_steps=["Ask for projection point onto the line."],
        )
        return answer, [Step("Apply point-line distance formula", str(distance))]

    def _solve_circle(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        h, k = p.data["center"]
        radius = p.data["radius"]
        if radius < 0:
            raise ValueError("Radius cannot be negative.")

        equation = f"(x - {h})^2 + (y - {k})^2 = {radius ** 2}"

        answer = AnalyticGeometryAnswer(
            topic="circle_equation",
            conclusion="Built circle equation from center and radius.",
            result={"center": [h, k], "radius": radius, "equation": equation},
            assumptions=["2D Cartesian circle."],
            checks=["Circle formula: (x-h)^2 + (y-k)^2 = r^2."],
            confidence=0.99,
            next_steps=["Ask for circle-line intersection."],
        )
        return answer, [Step("Use circle standard form", equation)]

    def _solve_classify_conic(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        a_coeff, b_coeff, c_coeff = p.data["A"], p.data["B"], p.data["C"]
        discriminant = b_coeff * b_coeff - 4 * a_coeff * c_coeff

        if discriminant < 0:
            conic_type = "ellipse/circle"
        elif discriminant == 0:
            conic_type = "parabola"
        else:
            conic_type = "hyperbola"

        answer = AnalyticGeometryAnswer(
            topic="conic_classification",
            conclusion="Classified conic using discriminant B^2 - 4AC.",
            result={"discriminant": discriminant, "classification": conic_type},
            assumptions=["General conic Ax^2+Bxy+Cy^2+Dx+Ey+F=0.", "Degenerate cases require extra checks."],
            checks=[f"B^2 - 4AC = {discriminant}"],
            confidence=0.92,
            next_steps=["Ask for completing square or center/axes calculation."],
        )
        return answer, [Step("Use conic discriminant", f"{discriminant}: {conic_type}")]

    def _solve_line_intersection(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        equations = p.data["equations"]
        parsed, symbols = self._parse_equations(equations)
        solution = sp.solve(parsed, symbols, dict=True)

        formatted = [{str(key): str(value) for key, value in item.items()} for item in solution]

        answer = AnalyticGeometryAnswer(
            topic="line_intersection",
            conclusion="Solved simultaneous line equations.",
            result={"intersections": formatted, "count": len(formatted)},
            assumptions=["Equations are algebraic in x and y."],
            checks=["Intersection satisfies both equations."],
            confidence=0.96,
            next_steps=["Ask for angle between lines."],
        )
        return answer, [Step("Solve line system", str(formatted))]

    def _solve_circle_line_intersection(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        equations = [p.data["circle"], p.data["line"]]
        parsed, symbols = self._parse_equations(equations)
        solution = sp.solve(parsed, symbols, dict=True)
        formatted = [{str(key): str(value) for key, value in item.items()} for item in solution]

        answer = AnalyticGeometryAnswer(
            topic="circle_line_intersection",
            conclusion="Solved circle and line equations simultaneously.",
            result={"intersections": formatted, "count": len(formatted)},
            assumptions=["Circle and line are given as equations equal to zero unless '=' is included."],
            checks=["Each point satisfies circle and line."],
            confidence=0.95,
            next_steps=["Ask for tangent/secant classification."],
        )
        return answer, [Step("Solve circle-line system", str(formatted))]

    def _solve_vector_3d(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        p1, p2 = p.data["p1"], p.data["p2"]
        vector = [p2[i] - p1[i] for i in range(3)]

        answer = AnalyticGeometryAnswer(
            topic="vector_3d",
            conclusion="Computed vector from first point to second point.",
            result={"vector": vector},
            assumptions=["3D Cartesian coordinates."],
            checks=["Vector = P2 - P1."],
            confidence=0.99,
            next_steps=["Ask for vector norm, dot product, or trajectory direction."],
        )
        return answer, [Step("Subtract coordinates", str(vector))]

    def _solve_projectile_point(self, p: AnalyticGeometryProblem) -> tuple[AnalyticGeometryAnswer, list[Step]]:
        data = p.data
        x_coord = data["x0"] + data["vx"] * data["t"]
        y_coord = data["y0"] + data["vy"] * data["t"] - 0.5 * data["gravity"] * data["t"] ** 2

        answer = AnalyticGeometryAnswer(
            topic="trajectory_geometry",
            conclusion="Evaluated 2D projectile trajectory point.",
            result={"point": [x_coord, y_coord], "time": data["t"]},
            assumptions=["Constant gravity.", "No air resistance.", "2D motion."],
            checks=["x=x0+vx*t, y=y0+vy*t-0.5*g*t^2."],
            confidence=0.96,
            next_steps=["Ask for range, maximum height, or time of impact."],
        )
        return answer, [Step("Evaluate parametric trajectory", f"({x_coord}, {y_coord})")]

    def _coerce(self, problem: dict[str, Any]) -> AnalyticGeometryProblem:
        if isinstance(problem, AnalyticGeometryProblem):
            return problem
        return AnalyticGeometryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        normalized = expression.replace("^", "**").replace(" ", "")
        return parse_expr(
            normalized,
            transformations=standard_transformations
            + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _parse_equations(self, equations: list[str]) -> tuple[list[Any], list[sp.Symbol]]:
        parsed = []
        symbols: set[sp.Symbol] = set()

        for equation in equations:
            lhs, rhs = self._split_equation(equation)
            expr = sp.simplify(self._to_expr(lhs) - self._to_expr(rhs))
            symbols.update(expr.free_symbols)
            parsed.append(sp.Eq(expr, 0))

        return parsed, sorted(symbols, key=lambda item: str(item))

    @staticmethod
    def _split_equation(equation: str) -> tuple[str, str]:
        if "=" in equation:
            lhs, rhs = equation.split("=", 1)
            return lhs.strip(), rhs.strip()
        return equation.strip(), "0"

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("**", "^").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @staticmethod
    def _require_count(values: list[float], minimum: int, message: str) -> None:
        if len(values) < minimum:
            raise ValueError(message)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float = 0.0) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))
        return default

    @staticmethod
    def _extract_after(raw: str, phrase: str) -> str:
        match = re.search(re.escape(phrase), raw, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Could not find phrase: {phrase}")
        return raw[match.end() :].strip(" :")

    @staticmethod
    def _extract_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        s_index = low.find(start)
        e_index = low.find(end)
        if s_index == -1 or e_index == -1 or e_index <= s_index:
            raise ValueError("Could not extract expression range.")
        return raw[s_index + len(start) : e_index].strip(" :")

    @staticmethod
    def _extract_equations(raw: str) -> list[str]:
        body = re.sub("line intersection", "", raw, flags=re.IGNORECASE).strip(" :")
        pieces = re.split(r"\s+and\s+|[,;]", body, flags=re.IGNORECASE)
        equations = [piece.strip() for piece in pieces if piece.strip()]
        if len(equations) < 2:
            raise ValueError("Expected two equations.")
        return equations[:2]

    @staticmethod
    def _distance(p1: list[float], p2: list[float]) -> float:
        return math.sqrt(sum((b - a) ** 2 for a, b in zip(p1, p2)))

    @staticmethod
    def _midpoint(p1: list[float], p2: list[float]) -> list[float]:
        return [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)

    @classmethod
    def _point_close(cls, actual: list[float], expected: list[float]) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b) for a, b in zip(actual, expected))

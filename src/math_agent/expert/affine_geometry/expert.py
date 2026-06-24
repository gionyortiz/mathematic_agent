"""Affine Geometry Expert Agent.

Complete affine-geometry reasoning subsystem.

Handles:
- affine points and vectors
- midpoint
- affine combinations
- barycentric coordinates
- collinearity
- parallel lines
- line equations
- affine transformations
- translation
- scaling
- shear
- rotation-like linear transforms
- determinant / area scale
- triangle area
- segment ratios
- affine independence
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AffineGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AffineGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AffineGeometryExpert(ExpertModule):
    name = "affine_geometry"
    description = (
        "Affine geometry expert for points, vectors, affine combinations, "
        "midpoints, collinearity, parallelism, affine transformations, "
        "barycentric coordinates, triangle area, and affine independence."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "midpoint between 0 0 and 4 6",
            "affine combination weight 0.25 point 0 0 point 8 4",
            "are points 0 0 2 2 4 4 collinear",
            "line through 0 0 and 2 2",
            "are lines slopes 2 and 2 parallel",
            "triangle area points 0 0 4 0 0 3",
            "translate point 2 3 by 5 -1",
            "scale point 2 3 by 2 4",
            "apply affine matrix 1 0 0 1 translation 5 -2 point 3 4",
            "barycentric coordinates point 1 1 triangle 0 0 4 0 0 4",
            "affine independent points 0 0 1 0 0 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "affine",
            "midpoint",
            "collinear",
            "collinearity",
            "parallel",
            "line through",
            "affine combination",
            "barycentric",
            "translation",
            "translate",
            "scale point",
            "shear",
            "affine transform",
            "affine transformation",
            "triangle area",
            "affine independent",
            "affine independence",
        )

        if any(term in q for term in terms):
            return 0.95

        if re.search(r"\bpoints?\b.*\bcollinear\b", q):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "midpoint"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 4, "midpoint requires two 2D points")
            return AffineGeometryProblem(
                kind="midpoint",
                raw_query=raw,
                data={"p1": nums[0:2], "p2": nums[2:4]},
            ).__dict__

        if self._mentions(q, "affine combination"):
            weight = self._extract_number_after(q, ("weight", "lambda", "t"), default=0.5)
            nums = self._extract_numbers(q)
            points = self._last_point_pairs(nums, 2)
            return AffineGeometryProblem(
                kind="affine_combination_two_points",
                raw_query=raw,
                data={"weight": weight, "p1": points[0], "p2": points[1]},
            ).__dict__

        if self._mentions(q, "collinear", "collinearity"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 6, "collinearity requires three 2D points")
            return AffineGeometryProblem(
                kind="collinearity_2d",
                raw_query=raw,
                data={"p1": nums[0:2], "p2": nums[2:4], "p3": nums[4:6]},
            ).__dict__

        if self._mentions(q, "line through"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 4, "line through requires two 2D points")
            return AffineGeometryProblem(
                kind="line_through_points",
                raw_query=raw,
                data={"p1": nums[0:2], "p2": nums[2:4]},
            ).__dict__

        if self._mentions(q, "parallel"):
            nums = self._extract_numbers(q)
            if "slope" in q or "slopes" in q:
                self._require_count(nums, 2, "parallel slopes require two slopes")
                return AffineGeometryProblem(
                    kind="parallel_slopes",
                    raw_query=raw,
                    data={"m1": nums[0], "m2": nums[1]},
                ).__dict__

            self._require_count(nums, 8, "parallel line test requires four 2D points")
            return AffineGeometryProblem(
                kind="parallel_lines_points",
                raw_query=raw,
                data={"a1": nums[0:2], "a2": nums[2:4], "b1": nums[4:6], "b2": nums[6:8]},
            ).__dict__

        if self._mentions(q, "triangle area"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 6, "triangle area requires three 2D points")
            return AffineGeometryProblem(
                kind="triangle_area",
                raw_query=raw,
                data={"p1": nums[0:2], "p2": nums[2:4], "p3": nums[4:6]},
            ).__dict__

        if self._mentions(q, "apply affine matrix", "affine matrix", "affine transform", "affine transformation"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 8, "affine transform requires 2x2 matrix, translation, and point")
            return AffineGeometryProblem(
                kind="affine_transform_2d",
                raw_query=raw,
                data={
                    "matrix": [[nums[0], nums[1]], [nums[2], nums[3]]],
                    "translation": nums[4:6],
                    "point": nums[6:8],
                },
            ).__dict__

        if self._mentions(q, "translate", "translation"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 4, "translation requires point x y and vector dx dy")
            return AffineGeometryProblem(
                kind="translation",
                raw_query=raw,
                data={"point": nums[0:2], "vector": nums[2:4]},
            ).__dict__

        if self._mentions(q, "scale point", "scaling"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 4, "scaling requires point x y and scales sx sy")
            return AffineGeometryProblem(
                kind="scale_point",
                raw_query=raw,
                data={"point": nums[0:2], "scale": nums[2:4]},
            ).__dict__

        if self._mentions(q, "barycentric"):
            nums = self._extract_numbers(q)
            self._require_count(nums, 8, "barycentric requires point plus triangle vertices")
            return AffineGeometryProblem(
                kind="barycentric_coordinates_2d",
                raw_query=raw,
                data={"point": nums[0:2], "a": nums[2:4], "b": nums[4:6], "c": nums[6:8]},
            ).__dict__

        if self._mentions(q, "affine independent", "affine independence"):
            nums = self._extract_numbers(q)
            if len(nums) == 6:
                return AffineGeometryProblem(
                    kind="affine_independence_2d",
                    raw_query=raw,
                    data={"p1": nums[0:2], "p2": nums[2:4], "p3": nums[4:6]},
                ).__dict__
            raise ValueError("2D affine independence test currently expects three 2D points.")

        raise ValueError("Could not parse affine geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "midpoint": self._solve_midpoint,
            "affine_combination_two_points": self._solve_affine_combination,
            "collinearity_2d": self._solve_collinearity,
            "line_through_points": self._solve_line_through_points,
            "parallel_slopes": self._solve_parallel_slopes,
            "parallel_lines_points": self._solve_parallel_lines_points,
            "triangle_area": self._solve_triangle_area,
            "translation": self._solve_translation,
            "scale_point": self._solve_scale_point,
            "affine_transform_2d": self._solve_affine_transform,
            "barycentric_coordinates_2d": self._solve_barycentric,
            "affine_independence_2d": self._solve_affine_independence,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown affine geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AffineGeometryAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "midpoint":
                expected = self._midpoint(p.data["p1"], p.data["p2"])
                ok = self._point_close(result["midpoint"], expected)

            elif p.kind == "affine_combination_two_points":
                expected = self._affine_combo(p.data["weight"], p.data["p1"], p.data["p2"])
                ok = self._point_close(result["point"], expected)

            elif p.kind == "collinearity_2d":
                expected = self._det2(
                    self._sub(p.data["p2"], p.data["p1"]),
                    self._sub(p.data["p3"], p.data["p1"]),
                )
                ok = result["is_collinear"] == self._close(expected, 0.0)

            elif p.kind == "triangle_area":
                expected = abs(
                    self._det2(
                        self._sub(p.data["p2"], p.data["p1"]),
                        self._sub(p.data["p3"], p.data["p1"]),
                    )
                ) / 2
                ok = self._close(result["area"], expected)

            elif p.kind == "translation":
                expected = [p.data["point"][0] + p.data["vector"][0], p.data["point"][1] + p.data["vector"][1]]
                ok = self._point_close(result["translated_point"], expected)

            elif p.kind == "scale_point":
                expected = [p.data["point"][0] * p.data["scale"][0], p.data["point"][1] * p.data["scale"][1]]
                ok = self._point_close(result["scaled_point"], expected)

            elif p.kind == "affine_transform_2d":
                expected = self._apply_affine(p.data["matrix"], p.data["translation"], p.data["point"])
                ok = self._point_close(result["transformed_point"], expected)

            elif p.kind == "barycentric_coordinates_2d":
                bary = result["barycentric"]
                reconstructed = [
                    bary[0] * p.data["a"][0] + bary[1] * p.data["b"][0] + bary[2] * p.data["c"][0],
                    bary[0] * p.data["a"][1] + bary[1] * p.data["b"][1] + bary[2] * p.data["c"][1],
                ]
                ok = self._point_close(reconstructed, p.data["point"]) and self._close(sum(bary), 1.0)

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AffineGeometryAnswer):
            return f"Affine geometry result: {answer}"

        lines = [
            "Affine Geometry Expert Decision",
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

    def _solve_midpoint(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        point = self._midpoint(p.data["p1"], p.data["p2"])
        answer = AffineGeometryAnswer(
            topic="midpoint",
            conclusion="Computed the midpoint as the average of two affine points.",
            result={"midpoint": point},
            assumptions=["Points are 2D Cartesian coordinates."],
            checks=[f"midpoint = ((x1+x2)/2, (y1+y2)/2) = {point}"],
            confidence=0.99,
            next_steps=["Ask for segment ratio or affine combination."],
        )
        return answer, [Step("Average the two points", f"M = (P+Q)/2 = {point}")]

    def _solve_affine_combination(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        t = p.data["weight"]
        point = self._affine_combo(t, p.data["p1"], p.data["p2"])
        answer = AffineGeometryAnswer(
            topic="affine_combination",
            conclusion="Computed affine combination (1-t)P + tQ.",
            result={"point": point, "weight": t},
            assumptions=["Two-point affine interpolation.", "Weights sum to 1."],
            checks=[f"point = (1-{t})P + {t}Q = {point}"],
            confidence=0.99,
            next_steps=["Ask for barycentric coordinates in a triangle."],
        )
        return answer, [Step("Use affine interpolation", f"(1-t)P + tQ = {point}")]

    def _solve_collinearity(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        v1 = self._sub(p.data["p2"], p.data["p1"])
        v2 = self._sub(p.data["p3"], p.data["p1"])
        determinant = self._det2(v1, v2)
        is_collinear = self._close(determinant, 0.0)
        answer = AffineGeometryAnswer(
            topic="collinearity",
            conclusion="Tested collinearity using a 2D determinant.",
            result={"is_collinear": is_collinear, "determinant": determinant},
            assumptions=["Three 2D points."],
            checks=[f"det(P2-P1, P3-P1) = {determinant}"],
            confidence=0.99,
            next_steps=["Ask for the line equation through the points."],
        )
        return answer, [Step("Use determinant test", f"det={determinant}; collinear={is_collinear}")]

    def _solve_line_through_points(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        p1 = p.data["p1"]
        p2 = p.data["p2"]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        if self._close(dx, 0.0):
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

        answer = AffineGeometryAnswer(
            topic="line_equation",
            conclusion="Constructed affine line through two points.",
            result=result,
            assumptions=["2D Cartesian line."],
            checks=["Line direction is P2 - P1."],
            confidence=0.98,
            next_steps=["Ask for parallel line or point-line relation."],
        )
        return answer, [Step("Build line from two points", str(result))]

    def _solve_parallel_slopes(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        m1 = p.data["m1"]
        m2 = p.data["m2"]
        parallel = self._close(m1, m2)
        answer = AffineGeometryAnswer(
            topic="parallelism",
            conclusion="Compared slopes for parallelism.",
            result={"are_parallel": parallel, "slope_1": m1, "slope_2": m2},
            assumptions=["Nonvertical lines represented by slopes."],
            checks=[f"m1 == m2: {parallel}"],
            confidence=0.99,
            next_steps=["Ask for parallel line test using points."],
        )
        return answer, [Step("Compare slopes", f"{m1} vs {m2}")]

    def _solve_parallel_lines_points(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        d1 = self._sub(p.data["a2"], p.data["a1"])
        d2 = self._sub(p.data["b2"], p.data["b1"])
        determinant = self._det2(d1, d2)
        parallel = self._close(determinant, 0.0)
        answer = AffineGeometryAnswer(
            topic="parallelism",
            conclusion="Tested parallelism using direction-vector determinant.",
            result={"are_parallel": parallel, "determinant": determinant},
            assumptions=["Each line is represented by two distinct 2D points."],
            checks=[f"det(direction1, direction2) = {determinant}"],
            confidence=0.99,
            next_steps=["Ask for line intersection."],
        )
        return answer, [Step("Use direction determinant", f"det={determinant}; parallel={parallel}")]

    def _solve_triangle_area(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        v1 = self._sub(p.data["p2"], p.data["p1"])
        v2 = self._sub(p.data["p3"], p.data["p1"])
        determinant = self._det2(v1, v2)
        area = abs(determinant) / 2
        answer = AffineGeometryAnswer(
            topic="triangle_area",
            conclusion="Computed triangle area using affine determinant.",
            result={"area": area, "signed_double_area": determinant},
            assumptions=["2D triangle vertices."],
            checks=[f"area = |det(P2-P1, P3-P1)|/2 = {area}"],
            confidence=0.99,
            next_steps=["Ask for barycentric coordinates or affine independence."],
        )
        return answer, [Step("Use determinant area formula", f"area={area}")]

    def _solve_translation(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        point = [p.data["point"][0] + p.data["vector"][0], p.data["point"][1] + p.data["vector"][1]]
        answer = AffineGeometryAnswer(
            topic="translation",
            conclusion="Translated the point by adding the displacement vector.",
            result={"translated_point": point},
            assumptions=["2D translation vector."],
            checks=[f"P' = P + v = {point}"],
            confidence=0.99,
            next_steps=["Ask for full affine matrix transform."],
        )
        return answer, [Step("Add translation vector", f"P'={point}")]

    def _solve_scale_point(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        point = [p.data["point"][0] * p.data["scale"][0], p.data["point"][1] * p.data["scale"][1]]
        answer = AffineGeometryAnswer(
            topic="scaling",
            conclusion="Scaled point coordinates by axis scale factors.",
            result={"scaled_point": point},
            assumptions=["Scaling is about the origin."],
            checks=[f"P' = (sx*x, sy*y) = {point}"],
            confidence=0.98,
            next_steps=["Ask for scaling about a custom center."],
        )
        return answer, [Step("Apply coordinate scaling", f"P'={point}")]

    def _solve_affine_transform(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        transformed = self._apply_affine(p.data["matrix"], p.data["translation"], p.data["point"])
        det = self._matrix_det2(p.data["matrix"])
        answer = AffineGeometryAnswer(
            topic="affine_transformation",
            conclusion="Applied x' = A x + b.",
            result={"transformed_point": transformed, "area_scale": det},
            assumptions=["2D affine transformation with 2x2 matrix and translation vector."],
            checks=[f"x' = A x + b = {transformed}", f"det(A) = area scale = {det}"],
            confidence=0.99,
            next_steps=["Ask whether the transform preserves parallelism or area."],
        )
        return answer, [Step("Apply affine transform", f"x'={transformed}, det={det}")]

    def _solve_barycentric(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        bary = self._barycentric(p.data["point"], p.data["a"], p.data["b"], p.data["c"])
        inside = all(value >= -1e-9 for value in bary) and self._close(sum(bary), 1.0)
        answer = AffineGeometryAnswer(
            topic="barycentric_coordinates",
            conclusion="Computed barycentric coordinates relative to a triangle.",
            result={"barycentric": bary, "inside_or_on_triangle": inside},
            assumptions=["Triangle is nondegenerate.", "Coordinates are 2D."],
            checks=[f"l1 + l2 + l3 = {sum(bary)}"],
            confidence=0.97,
            next_steps=["Ask for affine interpolation over triangle vertices."],
        )
        return answer, [Step("Solve barycentric coordinates", f"bary={bary}")]

    def _solve_affine_independence(self, p: AffineGeometryProblem) -> tuple[AffineGeometryAnswer, list[Step]]:
        determinant = self._det2(
            self._sub(p.data["p2"], p.data["p1"]),
            self._sub(p.data["p3"], p.data["p1"]),
        )
        independent = not self._close(determinant, 0.0)
        answer = AffineGeometryAnswer(
            topic="affine_independence",
            conclusion="Tested affine independence using determinant nonzero condition.",
            result={"affine_independent": independent, "determinant": determinant},
            assumptions=["Three 2D points are affine independent iff they are not collinear."],
            checks=[f"det = {determinant}; independent = {independent}"],
            confidence=0.99,
            next_steps=["Ask for triangle area or barycentric coordinates."],
        )
        return answer, [Step("Check determinant nonzero", f"det={determinant}")]

    def _coerce(self, problem: dict[str, Any]) -> AffineGeometryProblem:
        if isinstance(problem, AffineGeometryProblem):
            return problem
        return AffineGeometryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float = 0.0) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"{re.escape(anchor)}\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))
        return default

    @staticmethod
    def _require_count(values: list[float], minimum: int, message: str) -> None:
        if len(values) < minimum:
            raise ValueError(message)

    @staticmethod
    def _last_point_pairs(values: list[float], count: int) -> list[list[float]]:
        needed = count * 2
        if len(values) < needed:
            raise ValueError(f"Expected {count} 2D point(s).")
        nums = values[-needed:]
        return [nums[i:i + 2] for i in range(0, needed, 2)]

    @staticmethod
    def _midpoint(p1: list[float], p2: list[float]) -> list[float]:
        return [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]

    @staticmethod
    def _affine_combo(t: float, p1: list[float], p2: list[float]) -> list[float]:
        return [(1 - t) * p1[0] + t * p2[0], (1 - t) * p1[1] + t * p2[1]]

    @staticmethod
    def _sub(a: list[float], b: list[float]) -> list[float]:
        return [a[0] - b[0], a[1] - b[1]]

    @staticmethod
    def _det2(a: list[float], b: list[float]) -> float:
        return a[0] * b[1] - a[1] * b[0]

    @staticmethod
    def _matrix_det2(matrix: list[list[float]]) -> float:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

    @staticmethod
    def _apply_affine(matrix: list[list[float]], translation: list[float], point: list[float]) -> list[float]:
        return [
            matrix[0][0] * point[0] + matrix[0][1] * point[1] + translation[0],
            matrix[1][0] * point[0] + matrix[1][1] * point[1] + translation[1],
        ]

    @classmethod
    def _barycentric(
        cls,
        p: list[float],
        a: list[float],
        b: list[float],
        c: list[float],
    ) -> list[float]:
        v0 = cls._sub(b, a)
        v1 = cls._sub(c, a)
        v2 = cls._sub(p, a)

        denom = cls._det2(v0, v1)
        if cls._close(denom, 0.0):
            raise ValueError("Triangle is degenerate; barycentric coordinates are undefined.")

        beta = cls._det2(v2, v1) / denom
        gamma = cls._det2(v0, v2) / denom
        alpha = 1 - beta - gamma

        return [alpha, beta, gamma]

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)

    @classmethod
    def _point_close(cls, actual: list[float], expected: list[float]) -> bool:
        return all(cls._close(a, b) for a, b in zip(actual, expected))

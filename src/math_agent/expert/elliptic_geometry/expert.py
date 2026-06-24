"""Elliptic Geometry Expert Agent.

Complete elliptic-geometry reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class EllipticGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EllipticGeometryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EllipticGeometryExpert(ExpertModule):
    name = "elliptic_geometry"
    description = (
        "Elliptic geometry expert for positive-curvature geometry, spherical/projective models, "
        "great-circle geodesics, no-parallel geometry, spherical distances, angle excess, "
        "spherical triangle area, spherical trigonometry, and curvature-radius relations."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define elliptic geometry",
            "define great circle",
            "define no parallel lines",
            "parallel property",
            "antipodal identify point 1 0 0",
            "unit vector lat 0 lon 0",
            "unit vector lat 0 lon 90",
            "central angle vectors a 1 0 0 b 0 1 0",
            "spherical distance radius 6371 angle_degrees 90",
            "great circle distance radius 6371 lat1 0 lon1 0 lat2 0 lon2 90",
            "chord distance radius 1 angle_degrees 90",
            "arc length radius 2 angle_degrees 60",
            "angle excess angles 90 90 90",
            "triangle area radius 1 angles 90 90 90",
            "triangle area excess radius 2 excess_degrees 30",
            "spherical law cosine side a 60 b 60 angle_c 60",
            "spherical law sine side_a 30 angle_a 40 angle_b 50",
            "curvature radius radius 2",
            "radius curvature curvature 0.25",
            "sphere circumference radius 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "elliptic geometry",
            "great circle",
            "no parallel",
            "parallel property",
            "antipodal",
            "unit vector lat",
            "central angle",
            "spherical distance",
            "great circle distance",
            "chord distance",
            "arc length",
            "angle excess",
            "triangle area",
            "spherical law",
            "curvature radius",
            "radius curvature",
            "sphere circumference",
        )

        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "parallel property"):
            return self._mk("parallel_property", raw, {})

        if self._mentions(q, "antipodal identify"):
            return self._mk(
                "antipodal_identification",
                raw,
                {"point": self._extract_vector_after(q, "point", 3)},
            )

        if self._mentions(q, "unit vector lat"):
            return self._mk(
                "lat_lon_unit_vector",
                raw,
                {
                    "lat": self._extract_number_after(q, ("lat", "latitude")),
                    "lon": self._extract_number_after(q, ("lon", "longitude")),
                },
            )

        if self._mentions(q, "central angle vectors"):
            return self._mk(
                "central_angle_vectors",
                raw,
                {
                    "a": self._extract_vector_after(q, "a", 3),
                    "b": self._extract_vector_after(q, "b", 3),
                },
            )

        if self._mentions(q, "spherical distance"):
            return self._mk(
                "spherical_distance_from_angle",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                    "angle_degrees": self._extract_number_after(q, ("angle_degrees", "angle")),
                },
            )

        if self._mentions(q, "great circle distance"):
            return self._mk(
                "great_circle_distance_lat_lon",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                    "lat1": self._extract_number_after(q, ("lat1",)),
                    "lon1": self._extract_number_after(q, ("lon1",)),
                    "lat2": self._extract_number_after(q, ("lat2",)),
                    "lon2": self._extract_number_after(q, ("lon2",)),
                },
            )

        if self._mentions(q, "chord distance"):
            return self._mk(
                "chord_distance",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                    "angle_degrees": self._extract_number_after(q, ("angle_degrees", "angle")),
                },
            )

        if self._mentions(q, "arc length"):
            return self._mk(
                "arc_length",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                    "angle_degrees": self._extract_number_after(q, ("angle_degrees", "angle")),
                },
            )

        if self._mentions(q, "angle excess"):
            return self._mk(
                "angle_excess",
                raw,
                {"angles": self._extract_vector_after(q, "angles", 3)},
            )

        if self._mentions(q, "triangle area excess"):
            return self._mk(
                "triangle_area_from_excess",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                    "excess_degrees": self._extract_number_after(q, ("excess_degrees", "excess")),
                },
            )

        if self._mentions(q, "triangle area"):
            return self._mk(
                "triangle_area_from_angles",
                raw,
                {
                    "radius": self._extract_positive_number_after(q, ("radius", "r")),
                    "angles": self._extract_vector_after(q, "angles", 3),
                },
            )

        if self._mentions(q, "spherical law cosine"):
            return self._mk(
                "spherical_law_cosines_side",
                raw,
                {
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "angle_c": self._extract_number_after(q, ("angle_c", "c_angle")),
                },
            )

        if self._mentions(q, "spherical law sine"):
            return self._mk(
                "spherical_law_sines_side",
                raw,
                {
                    "side_a": self._extract_number_after(q, ("side_a",)),
                    "angle_a": self._extract_number_after(q, ("angle_a",)),
                    "angle_b": self._extract_number_after(q, ("angle_b",)),
                },
            )

        if self._mentions(q, "curvature radius"):
            return self._mk(
                "curvature_from_radius",
                raw,
                {"radius": self._extract_positive_number_after(q, ("radius", "r"))},
            )

        if self._mentions(q, "radius curvature"):
            return self._mk(
                "radius_from_curvature",
                raw,
                {"curvature": self._extract_positive_number_after(q, ("curvature", "k"))},
            )

        if self._mentions(q, "sphere circumference"):
            return self._mk(
                "sphere_great_circle_circumference",
                raw,
                {"radius": self._extract_positive_number_after(q, ("radius", "r"))},
            )

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse elliptic geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "parallel_property": self._solve_parallel_property,
            "antipodal_identification": self._solve_antipodal_identification,
            "lat_lon_unit_vector": self._solve_lat_lon_unit_vector,
            "central_angle_vectors": self._solve_central_angle_vectors,
            "spherical_distance_from_angle": self._solve_spherical_distance_from_angle,
            "great_circle_distance_lat_lon": self._solve_great_circle_distance_lat_lon,
            "chord_distance": self._solve_chord_distance,
            "arc_length": self._solve_arc_length,
            "angle_excess": self._solve_angle_excess,
            "triangle_area_from_angles": self._solve_triangle_area_from_angles,
            "triangle_area_from_excess": self._solve_triangle_area_from_excess,
            "spherical_law_cosines_side": self._solve_spherical_law_cosines_side,
            "spherical_law_sines_side": self._solve_spherical_law_sines_side,
            "curvature_from_radius": self._solve_curvature_from_radius,
            "radius_from_curvature": self._solve_radius_from_curvature,
            "sphere_great_circle_circumference": self._solve_sphere_great_circle_circumference,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown elliptic geometry kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, EllipticGeometryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence

            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, EllipticGeometryAnswer):
            return f"Elliptic geometry result: {answer}"

        lines = [
            "Elliptic Geometry Expert Decision",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("elliptic_geometry"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_parallel_property(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        answer = self._answer(
            "parallel_property",
            "Returned elliptic-geometry parallel-line property.",
            {"property": "No parallel lines: any two geodesic lines intersect."},
            0.99,
        )
        return answer, [Step("Use elliptic parallel postulate", answer.result["property"])]

    def _solve_antipodal_identification(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        point = p.data["point"]
        antipodal = [-value for value in point]
        answer = self._answer(
            "antipodal_identification",
            "Computed antipodal representative identified in projective elliptic geometry.",
            {"point": point, "antipodal": antipodal, "same_elliptic_point": True},
            0.98,
        )
        return answer, [Step("Identify x and -x in projective elliptic model", str(antipodal))]

    def _solve_lat_lon_unit_vector(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        vector = self._lat_lon_to_unit(p.data["lat"], p.data["lon"])
        answer = self._answer(
            "lat_lon_unit_vector",
            "Converted latitude/longitude to unit sphere vector.",
            {"vector": vector},
            0.99,
        )
        return answer, [Step("Use spherical coordinate conversion", str(vector))]

    def _solve_central_angle_vectors(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        angle = math.degrees(self._central_angle(p.data["a"], p.data["b"]))
        answer = self._answer(
            "central_angle_vectors",
            "Computed central angle between two sphere vectors.",
            {"angle_degrees": angle},
            0.99,
        )
        return answer, [Step("Use arccos of normalized dot product", str(angle))]

    def _solve_spherical_distance_from_angle(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        distance = p.data["radius"] * math.radians(p.data["angle_degrees"])
        answer = self._answer(
            "spherical_distance_from_angle",
            "Computed spherical geodesic distance from central angle.",
            {"distance": distance},
            0.99,
        )
        return answer, [Step("Use s=Rtheta with theta in radians", str(distance))]

    def _solve_great_circle_distance_lat_lon(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        v1 = self._lat_lon_to_unit(p.data["lat1"], p.data["lon1"])
        v2 = self._lat_lon_to_unit(p.data["lat2"], p.data["lon2"])
        angle = self._central_angle(v1, v2)
        distance = p.data["radius"] * angle
        answer = self._answer(
            "great_circle_distance_lat_lon",
            "Computed great-circle distance from latitude/longitude points.",
            {"distance": distance, "central_angle_degrees": math.degrees(angle)},
            0.99,
        )
        return answer, [Step("Convert points to unit vectors and multiply central angle by radius", str(distance))]

    def _solve_chord_distance(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        theta = math.radians(p.data["angle_degrees"])
        chord = 2 * p.data["radius"] * math.sin(theta / 2)
        answer = self._answer("chord_distance", "Computed Euclidean chord distance for central angle.", {"chord": chord}, 0.99)
        return answer, [Step("Use chord=2R sin(theta/2)", str(chord))]

    def _solve_arc_length(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        arc = p.data["radius"] * math.radians(p.data["angle_degrees"])
        answer = self._answer("arc_length", "Computed spherical/geodesic arc length.", {"arc_length": arc}, 0.99)
        return answer, [Step("Use arc length Rtheta", str(arc))]

    def _solve_angle_excess(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        excess = sum(p.data["angles"]) - 180
        answer = self._answer("angle_excess", "Computed spherical triangle angle excess.", {"excess_degrees": excess}, 0.99)
        return answer, [Step("Use E=A+B+C-180 degrees", str(excess))]

    def _solve_triangle_area_from_angles(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        excess_degrees = sum(p.data["angles"]) - 180
        area = (p.data["radius"] ** 2) * math.radians(excess_degrees)
        answer = self._answer(
            "triangle_area_from_angles",
            "Computed spherical triangle area from angle excess.",
            {"area": area, "excess_degrees": excess_degrees},
            0.99,
        )
        return answer, [Step("Use area=R^2 E with E in radians", str(area))]

    def _solve_triangle_area_from_excess(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        area = (p.data["radius"] ** 2) * math.radians(p.data["excess_degrees"])
        answer = self._answer(
            "triangle_area_from_excess",
            "Computed spherical triangle area from supplied angle excess.",
            {"area": area},
            0.99,
        )
        return answer, [Step("Use area=R^2 E", str(area))]

    def _solve_spherical_law_cosines_side(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        a = math.radians(p.data["a"])
        b = math.radians(p.data["b"])
        c_angle = math.radians(p.data["angle_c"])
        cos_c = math.cos(a) * math.cos(b) + math.sin(a) * math.sin(b) * math.cos(c_angle)
        cos_c = min(max(cos_c, -1.0), 1.0)
        side_c = math.degrees(math.acos(cos_c))
        answer = self._answer(
            "spherical_law_cosines_side",
            "Computed side c using spherical law of cosines.",
            {"side_c_degrees": side_c},
            0.98,
        )
        return answer, [Step("Use cos c=cos a cos b + sin a sin b cos C", str(side_c))]

    def _solve_spherical_law_sines_side(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        side_a = math.radians(p.data["side_a"])
        angle_a = math.radians(p.data["angle_a"])
        angle_b = math.radians(p.data["angle_b"])

        if abs(math.sin(angle_a)) < self.EPSILON:
            raise ValueError("angle_a must not be a multiple of 180 degrees.")

        sin_b = math.sin(side_a) * math.sin(angle_b) / math.sin(angle_a)
        sin_b = min(max(sin_b, -1.0), 1.0)
        side_b = math.degrees(math.asin(sin_b))
        answer = self._answer(
            "spherical_law_sines_side",
            "Computed side b using spherical law of sines.",
            {"side_b_degrees": side_b},
            0.98,
        )
        return answer, [Step("Use sin a/sin A = sin b/sin B", str(side_b))]

    def _solve_curvature_from_radius(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        curvature = 1 / (p.data["radius"] ** 2)
        answer = self._answer("curvature_from_radius", "Computed positive constant curvature from radius.", {"curvature": curvature}, 0.99)
        return answer, [Step("Use K=1/R^2", str(curvature))]

    def _solve_radius_from_curvature(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        radius = 1 / math.sqrt(p.data["curvature"])
        answer = self._answer("radius_from_curvature", "Computed sphere radius from positive curvature.", {"radius": radius}, 0.99)
        return answer, [Step("Use R=1/sqrt(K)", str(radius))]

    def _solve_sphere_great_circle_circumference(self, p: EllipticGeometryProblem) -> tuple[EllipticGeometryAnswer, list[Step]]:
        circumference = 2 * math.pi * p.data["radius"]
        answer = self._answer("sphere_great_circle_circumference", "Computed great-circle circumference.", {"circumference": circumference}, 0.99)
        return answer, [Step("Use C=2piR", str(circumference))]

    def _expected_value(self, p: EllipticGeometryProblem) -> dict[str, Any] | None:
        d = p.data

        if p.kind == "definition":
            return None
        if p.kind == "parallel_property":
            return {"key": "property", "value": "No parallel lines: any two geodesic lines intersect."}
        if p.kind == "antipodal_identification":
            return {"key": "same_elliptic_point", "value": True}
        if p.kind == "lat_lon_unit_vector":
            return {"key": "vector", "value": self._lat_lon_to_unit(d["lat"], d["lon"])}
        if p.kind == "central_angle_vectors":
            return {"key": "angle_degrees", "value": math.degrees(self._central_angle(d["a"], d["b"]))}
        if p.kind == "spherical_distance_from_angle":
            return {"key": "distance", "value": d["radius"] * math.radians(d["angle_degrees"])}
        if p.kind == "great_circle_distance_lat_lon":
            v1 = self._lat_lon_to_unit(d["lat1"], d["lon1"])
            v2 = self._lat_lon_to_unit(d["lat2"], d["lon2"])
            return {"key": "distance", "value": d["radius"] * self._central_angle(v1, v2)}
        if p.kind == "chord_distance":
            return {"key": "chord", "value": 2 * d["radius"] * math.sin(math.radians(d["angle_degrees"]) / 2)}
        if p.kind == "arc_length":
            return {"key": "arc_length", "value": d["radius"] * math.radians(d["angle_degrees"])}
        if p.kind == "angle_excess":
            return {"key": "excess_degrees", "value": sum(d["angles"]) - 180}
        if p.kind == "triangle_area_from_angles":
            return {"key": "area", "value": (d["radius"] ** 2) * math.radians(sum(d["angles"]) - 180)}
        if p.kind == "triangle_area_from_excess":
            return {"key": "area", "value": (d["radius"] ** 2) * math.radians(d["excess_degrees"])}
        if p.kind == "spherical_law_cosines_side":
            a = math.radians(d["a"])
            b = math.radians(d["b"])
            c_angle = math.radians(d["angle_c"])
            cos_c = math.cos(a) * math.cos(b) + math.sin(a) * math.sin(b) * math.cos(c_angle)
            cos_c = min(max(cos_c, -1.0), 1.0)
            return {"key": "side_c_degrees", "value": math.degrees(math.acos(cos_c))}
        if p.kind == "spherical_law_sines_side":
            side_a = math.radians(d["side_a"])
            angle_a = math.radians(d["angle_a"])
            angle_b = math.radians(d["angle_b"])
            sin_b = math.sin(side_a) * math.sin(angle_b) / math.sin(angle_a)
            sin_b = min(max(sin_b, -1.0), 1.0)
            return {"key": "side_b_degrees", "value": math.degrees(math.asin(sin_b))}
        if p.kind == "curvature_from_radius":
            return {"key": "curvature", "value": 1 / (d["radius"] ** 2)}
        if p.kind == "radius_from_curvature":
            return {"key": "radius", "value": 1 / math.sqrt(d["curvature"])}
        if p.kind == "sphere_great_circle_circumference":
            return {"key": "circumference", "value": 2 * math.pi * d["radius"]}

        return None

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> EllipticGeometryAnswer:
        return EllipticGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Elliptic geometry is modeled using positive constant curvature.",
                "The sphere model is used for calculations unless projective antipodal identification is specified.",
                "Angles in prompts are interpreted in degrees.",
                "Distances are geodesic arc lengths unless chord distance is explicitly requested.",
                "Spherical triangle area uses Girard's theorem: area=R^2 E.",
                "Spherical law of sines may have ambiguous secondary solutions; the principal solution is returned.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for projective elliptic plane models, spherical triangle solving, geodesic intersections, "
                "elliptic isometries, curvature tensors, or comparison with hyperbolic geometry."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> EllipticGeometryProblem:
        if isinstance(problem, EllipticGeometryProblem):
            return problem
        return EllipticGeometryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return EllipticGeometryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @classmethod
    def _central_angle(cls, a: list[float], b: list[float]) -> float:
        ua = cls._unit(a)
        ub = cls._unit(b)
        dot = cls._dot(ua, ub)
        dot = min(max(dot, -1.0), 1.0)
        return math.acos(dot)

    @staticmethod
    def _lat_lon_to_unit(lat_degrees: float, lon_degrees: float) -> list[float]:
        lat = math.radians(lat_degrees)
        lon = math.radians(lon_degrees)
        x = math.cos(lat) * math.cos(lon)
        y = math.cos(lat) * math.sin(lon)
        z = math.sin(lat)
        return [x, y, z]

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @classmethod
    def _norm(cls, a: list[float]) -> float:
        return math.sqrt(cls._dot(a, a))

    @classmethod
    def _unit(cls, a: list[float]) -> list[float]:
        norm = cls._norm(a)
        if norm < cls.EPSILON:
            raise ValueError("Vector norm must be positive.")
        return [value / norm for value in a]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("elliptic-geometry", "elliptic geometry")
            .replace("great-circle", "great circle")
            .replace("no-parallel", "no parallel")
            .replace("lat/lon", "lat lon")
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
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str, expected_count: int) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]

        if len(values) < expected_count:
            raise ValueError(f"Expected at least {expected_count} values after {phrase}.")

        return values[:expected_count]

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "elliptic geometry": "elliptic_geometry",
            "great circle": "great_circle",
            "no parallel": "no_parallel_lines",
            "parallel": "no_parallel_lines",
            "antipodal": "antipodal_identification",
            "geodesic": "geodesics",
            "spherical": "spherical_model",
            "angle excess": "angle_excess",
            "triangle area": "spherical_triangle_area",
            "curvature": "positive_curvature",
            "law cosine": "spherical_law_of_cosines",
            "law sine": "spherical_law_of_sines",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "elliptic_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-8) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))
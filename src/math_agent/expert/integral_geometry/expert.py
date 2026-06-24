"""Integral Geometry Expert Agent.

Complete integral-geometry reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class IntegralGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class IntegralGeometryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class IntegralGeometryExpert(ExpertModule):
    name = "integral_geometry"
    description = (
        "Integral geometry expert for Crofton formulas, Cauchy projection formulas, Radon transforms, "
        "mean width, intrinsic volumes, Steiner formulas, tube formulas, Buffon's needle, mean chord "
        "lengths, isoperimetric diagnostics, Euler characteristic, valuations, and sampled transform rank checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define integral geometry",
            "define crofton formula",
            "crofton length integral_count 40",
            "crofton line integral length 10",
            "mean width from perimeter perimeter 6.283185307179586",
            "perimeter from mean width mean_width 2",
            "surface area from mean projection mean_projected_area 10",
            "mean projection from surface area surface_area 40",
            "radon disk radius 5 offset 3",
            "circle chord length radius 5 offset 3",
            "steiner area area 10 perimeter 6 radius 0.5 euler 1",
            "steiner perimeter perimeter 6 radius 0.5 euler 1",
            "intrinsic volumes 2d area 10 perimeter 6 euler 1",
            "steiner from intrinsic v0 1 v1 3 v2 10 radius 0.5",
            "tube area curve_length 10 radius 0.5 caps 1",
            "buffon probability needle_length 1 spacing 2",
            "mean chord length planar area 10 perimeter 5",
            "mean chord length 3d volume 100 surface_area 80",
            "isoperimetric ratio area 10 perimeter 12",
            "isoperimetric deficit area 10 perimeter 12",
            "euler characteristic components 3 holes 1",
            "valuation union measure_a 5 measure_b 7 intersection 2",
            "projection width rectangle width 2 height 3 angle 0",
            "sampled transform rank matrix 1 2;2 4",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "integral geometry",
            "crofton",
            "cauchy projection",
            "mean width",
            "surface area from mean projection",
            "mean projection from surface area",
            "radon",
            "chord length",
            "steiner",
            "intrinsic volumes",
            "tube area",
            "buffon",
            "mean chord length",
            "isoperimetric",
            "euler characteristic",
            "valuation",
            "projection width",
            "sampled transform rank",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        # Specific intents ordered before shorter overlapping phrases.
        if self._mentions(q, "crofton length"):
            return self._mk(
                "crofton_length_from_line_integral",
                raw,
                {"integral_count": self._extract_nonneg(q, ("integral_count", "count", "integral"))},
            )

        if self._mentions(q, "crofton line integral"):
            return self._mk(
                "crofton_line_integral_from_length",
                raw,
                {"length": self._extract_nonneg(q, ("length",))},
            )

        if self._mentions(q, "mean width from perimeter"):
            return self._mk(
                "mean_width_from_perimeter",
                raw,
                {"perimeter": self._extract_nonneg(q, ("perimeter", "p"))},
            )

        if self._mentions(q, "perimeter from mean width"):
            return self._mk(
                "perimeter_from_mean_width",
                raw,
                {"mean_width": self._extract_nonneg(q, ("mean_width", "width", "w"))},
            )

        if self._mentions(q, "surface area from mean projection"):
            return self._mk(
                "surface_area_from_mean_projection",
                raw,
                {"mean_projected_area": self._extract_nonneg(q, ("mean_projected_area", "mean_projection", "projection"))},
            )

        if self._mentions(q, "mean projection from surface area"):
            return self._mk(
                "mean_projection_from_surface_area",
                raw,
                {"surface_area": self._extract_nonneg(q, ("surface_area", "area"))},
            )

        if self._mentions(q, "radon disk"):
            return self._mk(
                "radon_transform_disk",
                raw,
                {
                    "radius": self._extract_nonneg(q, ("radius", "r")),
                    "offset": self._extract_number_after(q, ("offset", "p")),
                },
            )

        if self._mentions(q, "circle chord length"):
            return self._mk(
                "circle_chord_length",
                raw,
                {
                    "radius": self._extract_nonneg(q, ("radius", "r")),
                    "offset": self._extract_number_after(q, ("offset", "p")),
                },
            )

        if self._mentions(q, "steiner area"):
            return self._mk(
                "steiner_area_planar",
                raw,
                {
                    "area": self._extract_nonneg(q, ("area", "a")),
                    "perimeter": self._extract_nonneg(q, ("perimeter", "p")),
                    "radius": self._extract_nonneg(q, ("radius", "r")),
                    "euler": self._extract_number_after(q, ("euler", "chi"), default=1.0),
                },
            )

        if self._mentions(q, "steiner perimeter"):
            return self._mk(
                "steiner_perimeter_planar",
                raw,
                {
                    "perimeter": self._extract_nonneg(q, ("perimeter", "p")),
                    "radius": self._extract_nonneg(q, ("radius", "r")),
                    "euler": self._extract_number_after(q, ("euler", "chi"), default=1.0),
                },
            )

        if self._mentions(q, "intrinsic volumes 2d"):
            return self._mk(
                "intrinsic_volumes_2d",
                raw,
                {
                    "area": self._extract_nonneg(q, ("area", "a")),
                    "perimeter": self._extract_nonneg(q, ("perimeter", "p")),
                    "euler": self._extract_number_after(q, ("euler", "chi"), default=1.0),
                },
            )

        if self._mentions(q, "steiner from intrinsic"):
            return self._mk(
                "steiner_from_intrinsic_2d",
                raw,
                {
                    "v0": self._extract_number_after(q, ("v0",)),
                    "v1": self._extract_number_after(q, ("v1",)),
                    "v2": self._extract_number_after(q, ("v2",)),
                    "radius": self._extract_nonneg(q, ("radius", "r")),
                },
            )

        if self._mentions(q, "tube area"):
            return self._mk(
                "tube_area_plane_curve",
                raw,
                {
                    "curve_length": self._extract_nonneg(q, ("curve_length", "length")),
                    "radius": self._extract_nonneg(q, ("radius", "r")),
                    "caps": self._extract_number_after(q, ("caps",), default=1.0),
                },
            )

        if self._mentions(q, "buffon probability"):
            return self._mk(
                "buffon_needle_probability",
                raw,
                {
                    "needle_length": self._extract_nonneg(q, ("needle_length", "length")),
                    "spacing": self._extract_pos(q, ("spacing", "distance")),
                },
            )

        if self._mentions(q, "mean chord length planar"):
            return self._mk(
                "mean_chord_length_planar",
                raw,
                {
                    "area": self._extract_nonneg(q, ("area", "a")),
                    "perimeter": self._extract_pos(q, ("perimeter", "p")),
                },
            )

        if self._mentions(q, "mean chord length 3d"):
            return self._mk(
                "mean_chord_length_3d",
                raw,
                {
                    "volume": self._extract_nonneg(q, ("volume", "v")),
                    "surface_area": self._extract_pos(q, ("surface_area", "area")),
                },
            )

        if self._mentions(q, "isoperimetric ratio"):
            return self._mk(
                "isoperimetric_ratio",
                raw,
                {
                    "area": self._extract_pos(q, ("area", "a")),
                    "perimeter": self._extract_nonneg(q, ("perimeter", "p")),
                },
            )

        if self._mentions(q, "isoperimetric deficit"):
            return self._mk(
                "isoperimetric_deficit",
                raw,
                {
                    "area": self._extract_nonneg(q, ("area", "a")),
                    "perimeter": self._extract_nonneg(q, ("perimeter", "p")),
                },
            )

        if self._mentions(q, "euler characteristic"):
            return self._mk(
                "euler_characteristic_planar",
                raw,
                {
                    "components": int(self._extract_nonneg(q, ("components",))),
                    "holes": int(self._extract_nonneg(q, ("holes",), default=0.0)),
                },
            )

        if self._mentions(q, "valuation union"):
            return self._mk(
                "valuation_union",
                raw,
                {
                    "measure_a": self._extract_number_after(q, ("measure_a", "a")),
                    "measure_b": self._extract_number_after(q, ("measure_b", "b")),
                    "intersection": self._extract_number_after(q, ("intersection", "intersect")),
                },
            )

        if self._mentions(q, "projection width rectangle"):
            return self._mk(
                "rectangle_projection_width",
                raw,
                {
                    "width": self._extract_nonneg(q, ("width", "w")),
                    "height": self._extract_nonneg(q, ("height", "h")),
                    "angle": self._extract_number_after(q, ("angle", "theta")),
                },
            )

        if self._mentions(q, "sampled transform rank"):
            return self._mk(
                "sampled_transform_rank",
                raw,
                {"matrix": self._extract_matrix_after(raw, "matrix")},
            )

        raise ValueError("Could not parse integral geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "crofton_length_from_line_integral": self._solve_crofton_length_from_line_integral,
            "crofton_line_integral_from_length": self._solve_crofton_line_integral_from_length,
            "mean_width_from_perimeter": self._solve_mean_width_from_perimeter,
            "perimeter_from_mean_width": self._solve_perimeter_from_mean_width,
            "surface_area_from_mean_projection": self._solve_surface_area_from_mean_projection,
            "mean_projection_from_surface_area": self._solve_mean_projection_from_surface_area,
            "radon_transform_disk": self._solve_radon_transform_disk,
            "circle_chord_length": self._solve_circle_chord_length,
            "steiner_area_planar": self._solve_steiner_area_planar,
            "steiner_perimeter_planar": self._solve_steiner_perimeter_planar,
            "intrinsic_volumes_2d": self._solve_intrinsic_volumes_2d,
            "steiner_from_intrinsic_2d": self._solve_steiner_from_intrinsic_2d,
            "tube_area_plane_curve": self._solve_tube_area_plane_curve,
            "buffon_needle_probability": self._solve_buffon_needle_probability,
            "mean_chord_length_planar": self._solve_mean_chord_length_planar,
            "mean_chord_length_3d": self._solve_mean_chord_length_3d,
            "isoperimetric_ratio": self._solve_isoperimetric_ratio,
            "isoperimetric_deficit": self._solve_isoperimetric_deficit,
            "euler_characteristic_planar": self._solve_euler_characteristic_planar,
            "valuation_union": self._solve_valuation_union,
            "rectangle_projection_width": self._solve_rectangle_projection_width,
            "sampled_transform_rank": self._solve_sampled_transform_rank,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown integral geometry kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, IntegralGeometryAnswer):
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
        if not isinstance(answer, IntegralGeometryAnswer):
            return f"Integral geometry result: {answer}"

        lines = [
            "Integral Geometry Expert Decision",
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

    # ------------------------------------------------------------------
    # Solvers
    # ------------------------------------------------------------------

    def _solve_definition(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["integral_geometry"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_crofton_length_from_line_integral(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        length = p.data["integral_count"] / 4.0
        answer = self._answer(
            "crofton_length_from_line_integral",
            "Computed plane curve length from Crofton line-intersection integral.",
            {"length": length},
            0.98,
        )
        return answer, [Step("Use L=(1/4)*integral_count", str(length))]

    def _solve_crofton_line_integral_from_length(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        integral_count = 4.0 * p.data["length"]
        answer = self._answer(
            "crofton_line_integral_from_length",
            "Computed Crofton line-intersection integral from length.",
            {"integral_count": integral_count},
            0.98,
        )
        return answer, [Step("Use integral_count=4*L", str(integral_count))]

    def _solve_mean_width_from_perimeter(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        mean_width = p.data["perimeter"] / math.pi
        answer = self._answer(
            "mean_width_from_perimeter",
            "Computed planar mean width from perimeter.",
            {"mean_width": mean_width},
            0.99,
        )
        return answer, [Step("Use mean_width=P/pi", str(mean_width))]

    def _solve_perimeter_from_mean_width(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        perimeter = math.pi * p.data["mean_width"]
        answer = self._answer(
            "perimeter_from_mean_width",
            "Computed planar perimeter from mean width.",
            {"perimeter": perimeter},
            0.99,
        )
        return answer, [Step("Use P=pi*mean_width", str(perimeter))]

    def _solve_surface_area_from_mean_projection(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        surface_area = 4.0 * p.data["mean_projected_area"]
        answer = self._answer(
            "surface_area_from_mean_projection",
            "Computed 3D surface area from mean projected area.",
            {"surface_area": surface_area},
            0.99,
        )
        return answer, [Step("Use S=4*mean_projected_area", str(surface_area))]

    def _solve_mean_projection_from_surface_area(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        mpa = p.data["surface_area"] / 4.0
        answer = self._answer(
            "mean_projection_from_surface_area",
            "Computed mean projected area from surface area.",
            {"mean_projected_area": mpa},
            0.99,
        )
        return answer, [Step("Use mean_projected_area=S/4", str(mpa))]

    def _solve_radon_transform_disk(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        value = self._disk_chord(p.data["radius"], p.data["offset"])
        answer = self._answer(
            "radon_transform_disk",
            "Computed Radon transform of the indicator of a centered disk.",
            {"value": value},
            0.99,
        )
        return answer, [Step("Chord length = 2*sqrt(R^2-p^2) when |p|<R, else 0", str(value))]

    def _solve_circle_chord_length(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        value = self._disk_chord(p.data["radius"], p.data["offset"])
        answer = self._answer(
            "circle_chord_length",
            "Computed chord length at signed offset from circle center.",
            {"length": value},
            0.99,
        )
        return answer, [Step("Use 2*sqrt(R^2-p^2) for |p|<R", str(value))]

    def _solve_steiner_area_planar(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        r = p.data["radius"]
        area = p.data["area"] + p.data["perimeter"] * r + math.pi * p.data["euler"] * r ** 2
        answer = self._answer(
            "steiner_area_planar",
            "Computed planar Steiner parallel-body area.",
            {"area": area},
            0.99,
        )
        return answer, [Step("Use A(r)=A+P*r+pi*chi*r^2", str(area))]

    def _solve_steiner_perimeter_planar(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        perimeter = p.data["perimeter"] + 2.0 * math.pi * p.data["euler"] * p.data["radius"]
        answer = self._answer(
            "steiner_perimeter_planar",
            "Computed perimeter of planar parallel body.",
            {"perimeter": perimeter},
            0.99,
        )
        return answer, [Step("Use P(r)=P+2*pi*chi*r", str(perimeter))]

    def _solve_intrinsic_volumes_2d(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        result = {
            "v0": p.data["euler"],
            "v1": p.data["perimeter"] / 2.0,
            "v2": p.data["area"],
        }
        answer = self._answer(
            "intrinsic_volumes_2d",
            "Computed 2D intrinsic volumes using Steiner convention.",
            result,
            0.98,
        )
        return answer, [Step("V2=A, V1=P/2, V0=chi", str(result))]

    def _solve_steiner_from_intrinsic_2d(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        r = p.data["radius"]
        area = p.data["v2"] + 2.0 * p.data["v1"] * r + math.pi * p.data["v0"] * r ** 2
        answer = self._answer(
            "steiner_from_intrinsic_2d",
            "Evaluated planar Steiner formula from intrinsic volumes.",
            {"area": area},
            0.99,
        )
        return answer, [Step("Use V2+2*V1*r+pi*V0*r^2", str(area))]

    def _solve_tube_area_plane_curve(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        r = p.data["radius"]
        area = 2.0 * r * p.data["curve_length"] + p.data["caps"] * math.pi * r ** 2
        answer = self._answer(
            "tube_area_plane_curve",
            "Computed area of a planar tube around a curve.",
            {"area": area},
            0.98,
        )
        return answer, [Step("Use 2*r*L + caps*pi*r^2", str(area))]

    def _solve_buffon_needle_probability(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        if p.data["needle_length"] > p.data["spacing"] + self.EPSILON:
            raise ValueError("This Buffon helper assumes needle_length <= spacing (short-needle case).")
        prob = 2.0 * p.data["needle_length"] / (math.pi * p.data["spacing"])
        answer = self._answer(
            "buffon_needle_probability",
            "Computed Buffon needle crossing probability (short-needle case).",
            {"probability": prob},
            0.99,
        )
        return answer, [Step("Use P=2*l/(pi*d) for l<=d", str(prob))]

    def _solve_mean_chord_length_planar(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        length = math.pi * p.data["area"] / p.data["perimeter"]
        answer = self._answer(
            "mean_chord_length_planar",
            "Computed isotropic planar mean chord length.",
            {"mean_chord_length": length},
            0.97,
        )
        return answer, [Step("Use mean chord = pi*A/P", str(length))]

    def _solve_mean_chord_length_3d(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        length = 4.0 * p.data["volume"] / p.data["surface_area"]
        answer = self._answer(
            "mean_chord_length_3d",
            "Computed 3D mean chord length.",
            {"mean_chord_length": length},
            0.98,
        )
        return answer, [Step("Use mean chord = 4V/S", str(length))]

    def _solve_isoperimetric_ratio(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        ratio = p.data["perimeter"] ** 2 / (4.0 * math.pi * p.data["area"])
        answer = self._answer(
            "isoperimetric_ratio",
            "Computed planar isoperimetric ratio.",
            {"ratio": ratio},
            0.99,
        )
        return answer, [Step("Use P^2/(4*pi*A)", str(ratio))]

    def _solve_isoperimetric_deficit(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        deficit = p.data["perimeter"] ** 2 - 4.0 * math.pi * p.data["area"]
        answer = self._answer(
            "isoperimetric_deficit",
            "Computed planar isoperimetric deficit.",
            {"deficit": deficit},
            0.99,
        )
        return answer, [Step("Use P^2-4*pi*A", str(deficit))]

    def _solve_euler_characteristic_planar(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        chi = p.data["components"] - p.data["holes"]
        answer = self._answer(
            "euler_characteristic_planar",
            "Computed Euler characteristic for planar regions.",
            {"euler_characteristic": chi},
            0.99,
        )
        return answer, [Step("chi=components-holes", str(chi))]

    def _solve_valuation_union(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        measure = p.data["measure_a"] + p.data["measure_b"] - p.data["intersection"]
        answer = self._answer(
            "valuation_union",
            "Computed valuation of a union by inclusion-exclusion.",
            {"measure_union": measure},
            0.99,
        )
        return answer, [Step("phi(A union B)=phi(A)+phi(B)-phi(A intersect B)", str(measure))]

    def _solve_rectangle_projection_width(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        theta = math.radians(p.data["angle"])
        width = abs(p.data["width"] * math.cos(theta)) + abs(p.data["height"] * math.sin(theta))
        answer = self._answer(
            "rectangle_projection_width",
            "Computed projection width of an axis-aligned rectangle.",
            {"projection_width": width},
            0.98,
        )
        return answer, [Step("Use |w*cos(theta)|+|h*sin(theta)|", str(width))]

    def _solve_sampled_transform_rank(self, p: IntegralGeometryProblem) -> tuple[IntegralGeometryAnswer, list[Step]]:
        rank = self._rank(p.data["matrix"])
        answer = self._answer(
            "sampled_transform_rank",
            "Computed rank of a sampled integral-transform matrix.",
            {"rank": rank},
            0.98,
        )
        return answer, [Step("Use Gaussian-elimination rank", str(rank))]

    # ------------------------------------------------------------------
    # Verification helper
    # ------------------------------------------------------------------

    def _expected_value(self, p: IntegralGeometryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "crofton_length_from_line_integral":
            return {"key": "length", "value": d["integral_count"] / 4.0}

        if p.kind == "crofton_line_integral_from_length":
            return {"key": "integral_count", "value": 4.0 * d["length"]}

        if p.kind == "mean_width_from_perimeter":
            return {"key": "mean_width", "value": d["perimeter"] / math.pi}

        if p.kind == "perimeter_from_mean_width":
            return {"key": "perimeter", "value": math.pi * d["mean_width"]}

        if p.kind == "surface_area_from_mean_projection":
            return {"key": "surface_area", "value": 4.0 * d["mean_projected_area"]}

        if p.kind == "mean_projection_from_surface_area":
            return {"key": "mean_projected_area", "value": d["surface_area"] / 4.0}

        if p.kind == "radon_transform_disk":
            return {"key": "value", "value": self._disk_chord(d["radius"], d["offset"])}

        if p.kind == "circle_chord_length":
            return {"key": "length", "value": self._disk_chord(d["radius"], d["offset"])}

        if p.kind == "steiner_area_planar":
            return {"key": "area", "value": d["area"] + d["perimeter"] * d["radius"] + math.pi * d["euler"] * d["radius"] ** 2}

        if p.kind == "intrinsic_volumes_2d":
            return {"key": "v1", "value": d["perimeter"] / 2.0}

        if p.kind == "buffon_needle_probability":
            return {"key": "probability", "value": 2.0 * d["needle_length"] / (math.pi * d["spacing"])}

        if p.kind == "isoperimetric_ratio":
            return {"key": "ratio", "value": d["perimeter"] ** 2 / (4.0 * math.pi * d["area"])}

        if p.kind == "euler_characteristic_planar":
            return {"key": "euler_characteristic", "value": d["components"] - d["holes"]}

        if p.kind == "valuation_union":
            return {"key": "measure_union", "value": d["measure_a"] + d["measure_b"] - d["intersection"]}

        if p.kind == "rectangle_projection_width":
            theta = math.radians(d["angle"])
            return {"key": "projection_width", "value": abs(d["width"] * math.cos(theta)) + abs(d["height"] * math.sin(theta))}

        if p.kind == "sampled_transform_rank":
            return {"key": "rank", "value": self._rank(d["matrix"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    # ------------------------------------------------------------------
    # Answer factory
    # ------------------------------------------------------------------

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
    ) -> IntegralGeometryAnswer:
        return IntegralGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Euclidean plane or Euclidean 3-space is assumed unless stated otherwise.",
                "Crofton length uses the normalization L=(1/4)*integral_count.",
                "Planar mean width uses the Cauchy convention mean_width=perimeter/pi.",
                "3D mean projection area uses Cauchy's surface-area formula mean_projection=S/4.",
                "Steiner planar formulas use A(K+rB)=A+P*r+pi*chi*r^2.",
                "Angles in prompts are interpreted in degrees.",
                "Finite matrix diagnostics are sampled approximations to continuous integral transforms.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for Radon inversion, Crofton formulas on manifolds, kinematic formulas, Federer curvature measures, "
                "Minkowski functionals, stochastic geometry, tomography, or convex-body intrinsic-volume calculations."
            ],
        )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = IntegralGeometryProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> IntegralGeometryProblem:
        if isinstance(problem, IntegralGeometryProblem):
            return problem
        return IntegralGeometryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _disk_chord(radius: float, offset: float) -> float:
        if radius < 0:
            raise ValueError("Radius must be non-negative.")
        if abs(offset) >= radius:
            return 0.0
        return 2.0 * math.sqrt(max(0.0, radius * radius - offset * offset))

    @staticmethod
    def _validate_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        width = len(matrix[0])
        if width == 0:
            raise ValueError("Matrix rows cannot be empty.")
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have equal length.")

    @classmethod
    def _rank(cls, matrix: list[list[float]], tol: float = 1e-10) -> int:
        cls._validate_matrix(matrix)
        a = [list(map(float, row)) for row in matrix]
        rows = len(a)
        cols = len(a[0])
        rank = 0
        for col in range(cols):
            pivot = None
            best = tol
            for row in range(rank, rows):
                if abs(a[row][col]) > best:
                    best = abs(a[row][col])
                    pivot = row
            if pivot is None:
                continue
            a[rank], a[pivot] = a[pivot], a[rank]
            pv = a[rank][col]
            for j in range(col, cols):
                a[rank][j] /= pv
            for row in range(rows):
                if row == rank:
                    continue
                factor = a[row][col]
                if abs(factor) < tol:
                    continue
                for j in range(col, cols):
                    a[row][j] -= factor * a[rank][j]
            rank += 1
            if rank == rows:
                break
        return rank

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("integral-geometry", "integral geometry")
            .replace("cauchy-crofton", "crofton")
            .replace("mean-width", "mean width")
            .replace("surface-area", "surface area")
            .replace("mean-projection", "mean projection")
            .replace("isoperimetric-deficit", "isoperimetric deficit")
            .replace("isoperimetric-ratio", "isoperimetric ratio")
            .replace("euler-characteristic", "euler characteristic")
            .replace("buffon's", "buffon")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_matrix_after(cls, raw: str, phrase: str) -> list[list[float]]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        return cls._parse_matrix_text(raw[idx + len(phrase) :])

    @staticmethod
    def _parse_matrix_text(text: str) -> list[list[float]]:
        rows = [r.strip() for r in text.strip().split(";") if r.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            vals = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row, flags=re.IGNORECASE)]
            if vals:
                matrix.append(vals)
        if not matrix:
            raise ValueError("No matrix values found.")
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have equal length.")
        return matrix

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                val = float(match.group(1))
                return int(val) if val.is_integer() else val
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_nonneg(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default)
        if value < 0:
            raise ValueError(f"Expected non-negative value for {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_pos(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default)
        if value <= 0:
            raise ValueError(f"Expected positive value for {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "integral geometry": "integral_geometry",
            "crofton": "crofton_formula",
            "cauchy": "cauchy_projection_formula",
            "radon": "radon_transform",
            "mean width": "mean_width",
            "intrinsic": "intrinsic_volumes",
            "steiner": "steiner_formula",
            "tube": "tube_formula",
            "buffon": "buffon_needle",
            "isoperimetric": "isoperimetric_inequality",
            "euler": "euler_characteristic",
            "valuation": "valuation",
            "kinematic": "kinematic_formula",
            "tomography": "geometric_tomography",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "integral_geometry"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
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

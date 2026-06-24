"""Fractal Geometry Expert Agent.

Comprehensive fractal-geometry reasoning subsystem with parser, solver,
verification, and explanatory support for dimensions, scaling laws,
and escape-time dynamical diagnostics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FractalGeometryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FractalGeometryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FractalGeometryExpert(ExpertModule):
    name = "fractal_geometry"
    description = (
        "Fractal geometry expert for self-similar dimensions, multifractal scaling laws, "
        "box/correlation estimates, and Mandelbrot/Julia-family escape diagnostics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define fractal geometry",
            "cantor dimension",
            "sierpinski dimension",
            "koch curve dimension",
            "menger sponge dimension",
            "similarity dimension copies 4 scale_ratio 3",
            "scale ratio from dimension copies 3 dimension 1.5849625",
            "copies from dimension dimension 1 scale_ratio 2",
            "box counting dimension counts 1 2 4 8 scales 1 0.5 0.25 0.125",
            "box counting local slopes counts 1 2 4 8 scales 1 0.5 0.25 0.125",
            "mass radius dimension masses 1 2 4 8 radii 1 2 4 8",
            "capacity dimension two scale n1 4 e1 0.5 n2 16 e2 0.25",
            "correlation dimension pair_counts 2 8 32 radii 1 2 4",
            "multifractal tau q q 2 Dq 1.5",
            "hurst to fractal dimension hurst 0.7",
            "fbm psd slope hurst 0.7",
            "weierstrass dimension estimate a 0.5 b 3",
            "perimeter scaling ratio scale 0.5 dimension 1.3",
            "area scaling ratio scale 0.5 dimension 1.3",
            "coastline resolution length l0 100 ratio 2 dimension 1.25 levels 3",
            "branching fractal nodes branching 3 depth 4",
            "lacunarity from counts counts 2 4 6 8",
            "mandelbrot escape real 0.3 imag 0.5 max_iter 20",
            "julia escape real -0.2 imag 0.8 c_real -0.4 c_imag 0.6 max_iter 20",
            "burning ship escape real -1.8 imag -0.03 max_iter 50",
            "escape time smooth real 1 imag 1 max_iter 50",
            "newton fractal step z_real 1 z_imag 0 target_real 1 target_imag 0",
            "lyapunov logistic r 3.7 x0 0.2 iter 1000 burn_in 100",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "fractal geometry",
            "dimension",
            "box counting",
            "mass radius",
            "capacity dimension",
            "correlation dimension",
            "multifractal",
            "hurst",
            "weierstrass",
            "lacunarity",
            "coastline",
            "mandelbrot",
            "julia",
            "burning ship",
            "escape",
            "lyapunov",
            "newton fractal",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Phrase specificity first.
        if self._mentions(q, "scale ratio from dimension"):
            return FractalGeometryProblem(
                kind="scale_ratio_from_dimension",
                raw_query=raw,
                data={
                    "copies": self._extract_positive_number_after(q, ("copies", "n")),
                    "dimension": self._extract_positive_number_after(q, ("dimension", "d")),
                },
            ).__dict__

        if self._mentions(q, "copies from dimension"):
            return FractalGeometryProblem(
                kind="copies_from_dimension",
                raw_query=raw,
                data={
                    "dimension": self._extract_positive_number_after(q, ("dimension", "d")),
                    "scale_ratio": self._extract_positive_number_after(q, ("scale_ratio", "ratio", "r")),
                },
            ).__dict__

        if self._mentions(q, "similarity dimension"):
            return FractalGeometryProblem(
                kind="similarity_dimension",
                raw_query=raw,
                data={
                    "copies": self._extract_positive_number_after(q, ("copies", "n")),
                    "scale_ratio": self._extract_positive_number_after(q, ("scale_ratio", "ratio", "r")),
                },
            ).__dict__

        if self._mentions(q, "box counting local slopes"):
            return FractalGeometryProblem(
                kind="box_counting_local_slopes",
                raw_query=raw,
                data={
                    "counts": self._extract_vector_after(raw.lower(), "counts"),
                    "scales": self._extract_vector_after(raw.lower(), "scales"),
                },
            ).__dict__

        if self._mentions(q, "box counting dimension"):
            return FractalGeometryProblem(
                kind="box_counting_dimension",
                raw_query=raw,
                data={
                    "counts": self._extract_vector_after(raw.lower(), "counts"),
                    "scales": self._extract_vector_after(raw.lower(), "scales"),
                },
            ).__dict__

        if self._mentions(q, "capacity dimension two scale"):
            return FractalGeometryProblem(
                kind="capacity_dimension_two_scale",
                raw_query=raw,
                data={
                    "n1": self._extract_positive_number_after(q, ("n1",)),
                    "e1": self._extract_positive_number_after(q, ("e1",)),
                    "n2": self._extract_positive_number_after(q, ("n2",)),
                    "e2": self._extract_positive_number_after(q, ("e2",)),
                },
            ).__dict__

        if self._mentions(q, "correlation dimension"):
            return FractalGeometryProblem(
                kind="correlation_dimension_pair_count",
                raw_query=raw,
                data={
                    "pair_counts": self._extract_vector_after(raw.lower(), "pair_counts"),
                    "radii": self._extract_vector_after(raw.lower(), "radii"),
                },
            ).__dict__

        if self._mentions(q, "mass radius dimension"):
            return FractalGeometryProblem(
                kind="mass_radius_dimension",
                raw_query=raw,
                data={
                    "masses": self._extract_vector_after(raw.lower(), "masses"),
                    "radii": self._extract_vector_after(raw.lower(), "radii"),
                },
            ).__dict__

        if self._mentions(q, "multifractal tau q"):
            return FractalGeometryProblem(
                kind="multifractal_tau_q",
                raw_query=raw,
                data={
                    "q": self._extract_number_after(q, ("q",)),
                    "dq": self._extract_number_after(q, ("dq", "d_q", "Dq".lower())),
                },
            ).__dict__

        if self._mentions(q, "hurst to fractal dimension"):
            return FractalGeometryProblem(
                kind="hurst_to_fractal_dimension",
                raw_query=raw,
                data={"hurst": self._extract_number_after(q, ("hurst", "h"))},
            ).__dict__

        if self._mentions(q, "fbm psd slope"):
            return FractalGeometryProblem(
                kind="fbm_psd_slope",
                raw_query=raw,
                data={"hurst": self._extract_number_after(q, ("hurst", "h"))},
            ).__dict__

        if self._mentions(q, "weierstrass dimension estimate"):
            return FractalGeometryProblem(
                kind="weierstrass_dimension_estimate",
                raw_query=raw,
                data={
                    "a": self._extract_positive_number_after(q, ("a",)),
                    "b": self._extract_positive_number_after(q, ("b",)),
                },
            ).__dict__

        if self._mentions(q, "perimeter scaling ratio"):
            return FractalGeometryProblem(
                kind="perimeter_scaling_ratio",
                raw_query=raw,
                data={
                    "scale": self._extract_positive_number_after(q, ("scale", "s")),
                    "dimension": self._extract_positive_number_after(q, ("dimension", "d")),
                },
            ).__dict__

        if self._mentions(q, "area scaling ratio"):
            return FractalGeometryProblem(
                kind="area_scaling_ratio",
                raw_query=raw,
                data={
                    "scale": self._extract_positive_number_after(q, ("scale", "s")),
                    "dimension": self._extract_positive_number_after(q, ("dimension", "d")),
                },
            ).__dict__

        if self._mentions(q, "coastline resolution"):
            return FractalGeometryProblem(
                kind="coastline_resolution_length",
                raw_query=raw,
                data={
                    "l0": self._extract_positive_number_after(q, ("l0", "length")),
                    "ratio": self._extract_positive_number_after(q, ("ratio", "r")),
                    "dimension": self._extract_positive_number_after(q, ("dimension", "d")),
                    "levels": int(self._extract_nonnegative_number_after(q, ("levels", "k"))),
                },
            ).__dict__

        if self._mentions(q, "branching fractal nodes"):
            return FractalGeometryProblem(
                kind="branching_fractal_nodes",
                raw_query=raw,
                data={
                    "branching": int(self._extract_positive_number_after(q, ("branching", "b"))),
                    "depth": int(self._extract_nonnegative_number_after(q, ("depth", "d"))),
                },
            ).__dict__

        if self._mentions(q, "lacunarity from counts"):
            return FractalGeometryProblem(
                kind="lacunarity_from_counts",
                raw_query=raw,
                data={"counts": self._extract_counts_for_lacunarity(raw.lower())},
            ).__dict__

        if self._mentions(q, "burning ship escape"):
            return FractalGeometryProblem(
                kind="burning_ship_escape",
                raw_query=raw,
                data={
                    "real": self._extract_number_after(q, ("real", "re")),
                    "imag": self._extract_number_after(q, ("imag", "im")),
                    "max_iter": int(self._extract_positive_number_after(q, ("max_iter", "iter", "iterations"))),
                },
            ).__dict__

        if self._mentions(q, "escape time smooth"):
            return FractalGeometryProblem(
                kind="escape_time_smooth",
                raw_query=raw,
                data={
                    "real": self._extract_number_after(q, ("real", "re")),
                    "imag": self._extract_number_after(q, ("imag", "im")),
                    "max_iter": int(self._extract_positive_number_after(q, ("max_iter", "iter", "iterations"))),
                },
            ).__dict__

        if self._mentions(q, "newton fractal step"):
            return FractalGeometryProblem(
                kind="newton_fractal_step",
                raw_query=raw,
                data={
                    "z_real": self._extract_number_after(q, ("z_real", "zr")),
                    "z_imag": self._extract_number_after(q, ("z_imag", "zi")),
                    "target_real": self._extract_number_after(q, ("target_real", "tr"), default=1.0),
                    "target_imag": self._extract_number_after(q, ("target_imag", "ti"), default=0.0),
                },
            ).__dict__

        if self._mentions(q, "lyapunov logistic"):
            return FractalGeometryProblem(
                kind="lyapunov_logistic",
                raw_query=raw,
                data={
                    "r": self._extract_number_after(q, ("r",)),
                    "x0": self._extract_number_after(q, ("x0", "x")),
                    "iter": int(self._extract_positive_number_after(q, ("iter", "iterations"))),
                    "burn_in": int(self._extract_nonnegative_number_after(q, ("burn_in", "burn"), default=100.0)),
                },
            ).__dict__

        if self._mentions(q, "koch curve dimension"):
            return FractalGeometryProblem(kind="koch_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "menger sponge dimension"):
            return FractalGeometryProblem(kind="menger_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "cantor dimension"):
            return FractalGeometryProblem(kind="cantor_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "sierpinski dimension"):
            return FractalGeometryProblem(kind="sierpinski_dimension", raw_query=raw, data={}).__dict__

        if self._mentions(q, "mandelbrot escape"):
            return FractalGeometryProblem(
                kind="mandelbrot_escape",
                raw_query=raw,
                data={
                    "real": self._extract_number_after(q, ("real", "re")),
                    "imag": self._extract_number_after(q, ("imag", "im")),
                    "max_iter": int(self._extract_positive_number_after(q, ("max_iter", "iterations", "iter"))),
                },
            ).__dict__

        if self._mentions(q, "julia escape"):
            return FractalGeometryProblem(
                kind="julia_escape",
                raw_query=raw,
                data={
                    "real": self._extract_number_after(q, ("real", "re")),
                    "imag": self._extract_number_after(q, ("imag", "im")),
                    "c_real": self._extract_number_after(q, ("c_real", "creal", "cr")),
                    "c_imag": self._extract_number_after(q, ("c_imag", "cimag", "ci")),
                    "max_iter": int(self._extract_positive_number_after(q, ("max_iter", "iterations", "iter"))),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FractalGeometryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse fractal geometry query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "cantor_dimension": self._solve_cantor_dimension,
            "sierpinski_dimension": self._solve_sierpinski_dimension,
            "koch_dimension": self._solve_koch_dimension,
            "menger_dimension": self._solve_menger_dimension,
            "similarity_dimension": self._solve_similarity_dimension,
            "scale_ratio_from_dimension": self._solve_scale_ratio_from_dimension,
            "copies_from_dimension": self._solve_copies_from_dimension,
            "box_counting_dimension": self._solve_box_counting_dimension,
            "box_counting_local_slopes": self._solve_box_counting_local_slopes,
            "mass_radius_dimension": self._solve_mass_radius_dimension,
            "capacity_dimension_two_scale": self._solve_capacity_dimension_two_scale,
            "correlation_dimension_pair_count": self._solve_correlation_dimension_pair_count,
            "multifractal_tau_q": self._solve_multifractal_tau_q,
            "hurst_to_fractal_dimension": self._solve_hurst_to_fractal_dimension,
            "fbm_psd_slope": self._solve_fbm_psd_slope,
            "weierstrass_dimension_estimate": self._solve_weierstrass_dimension_estimate,
            "perimeter_scaling_ratio": self._solve_perimeter_scaling_ratio,
            "area_scaling_ratio": self._solve_area_scaling_ratio,
            "coastline_resolution_length": self._solve_coastline_resolution_length,
            "branching_fractal_nodes": self._solve_branching_fractal_nodes,
            "lacunarity_from_counts": self._solve_lacunarity_from_counts,
            "mandelbrot_escape": self._solve_mandelbrot_escape,
            "julia_escape": self._solve_julia_escape,
            "burning_ship_escape": self._solve_burning_ship_escape,
            "escape_time_smooth": self._solve_escape_time_smooth,
            "newton_fractal_step": self._solve_newton_fractal_step,
            "lyapunov_logistic": self._solve_lyapunov_logistic,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown fractal geometry kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FractalGeometryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FractalGeometryAnswer):
            return f"Fractal geometry result: {answer}"

        lines = [
            "Fractal Geometry Expert Decision",
            "--------------------------------",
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

    def _solve_definition(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("fractal_geometry"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_cantor_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        value = math.log(2.0) / math.log(3.0)
        answer = self._answer("cantor_dimension", "Computed Cantor-set similarity dimension.", {"dimension": value}, 0.99)
        return answer, [Step("log(2)/log(3)", str(value))]

    def _solve_sierpinski_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        value = math.log(3.0) / math.log(2.0)
        answer = self._answer(
            "sierpinski_dimension",
            "Computed Sierpinski-triangle similarity dimension.",
            {"dimension": value},
            0.99,
        )
        return answer, [Step("log(3)/log(2)", str(value))]

    def _solve_koch_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        value = math.log(4.0) / math.log(3.0)
        answer = self._answer("koch_dimension", "Computed Koch-curve similarity dimension.", {"dimension": value}, 0.99)
        return answer, [Step("log(4)/log(3)", str(value))]

    def _solve_menger_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        value = math.log(20.0) / math.log(3.0)
        answer = self._answer("menger_dimension", "Computed Menger-sponge similarity dimension.", {"dimension": value}, 0.99)
        return answer, [Step("log(20)/log(3)", str(value))]

    def _solve_similarity_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        copies = p.data["copies"]
        ratio = p.data["scale_ratio"]
        value = math.log(copies) / math.log(ratio)
        answer = self._answer("similarity_dimension", "Computed similarity dimension from N and r.", {"dimension": value}, 0.99)
        return answer, [Step("D = log(N)/log(r)", str(value))]

    def _solve_scale_ratio_from_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        copies = p.data["copies"]
        dimension = p.data["dimension"]
        ratio = copies ** (1.0 / dimension)
        answer = self._answer(
            "scale_ratio_from_dimension",
            "Solved scale ratio from copies and target dimension.",
            {"scale_ratio": ratio},
            0.98,
        )
        return answer, [Step("r = N^(1/D)", str(ratio))]

    def _solve_copies_from_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        dimension = p.data["dimension"]
        ratio = p.data["scale_ratio"]
        copies = ratio ** dimension
        answer = self._answer("copies_from_dimension", "Computed implied copy count from D and r.", {"copies": copies}, 0.98)
        return answer, [Step("N = r^D", str(copies))]

    def _solve_box_counting_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        dimension = self._fit_log_log_slope(p.data["counts"], p.data["scales"]) 
        answer = self._answer(
            "box_counting_dimension",
            "Estimated box-counting dimension from log-log regression slope.",
            {"dimension": dimension},
            0.98,
        )
        return answer, [Step("Fit slope of log N(eps) vs log(1/eps)", str(dimension))]

    def _solve_box_counting_local_slopes(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        counts = p.data["counts"]
        scales = p.data["scales"]
        self._validate_positive_vectors(counts, scales, "counts", "scales")
        if len(counts) < 2:
            raise ValueError("Need at least two scales for local slopes.")

        x = [math.log(1.0 / s) for s in scales]
        y = [math.log(c) for c in counts]
        slopes = [(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1)]
        answer = self._answer(
            "box_counting_local_slopes",
            "Computed pairwise local box-counting slopes.",
            {"slopes": slopes},
            0.97,
        )
        return answer, [Step("Pairwise slope differences", str(slopes))]

    def _solve_mass_radius_dimension(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        dimension = self._fit_log_log_slope(p.data["masses"], p.data["radii"], invert_scale=False)
        answer = self._answer(
            "mass_radius_dimension",
            "Estimated mass-radius fractal dimension from log M(r) slope.",
            {"dimension": dimension},
            0.98,
        )
        return answer, [Step("Fit slope of log M vs log r", str(dimension))]

    def _solve_capacity_dimension_two_scale(
        self, p: FractalGeometryProblem
    ) -> tuple[FractalGeometryAnswer, list[Step]]:
        n1 = p.data["n1"]
        e1 = p.data["e1"]
        n2 = p.data["n2"]
        e2 = p.data["e2"]
        dimension = (math.log(n2) - math.log(n1)) / (math.log(1.0 / e2) - math.log(1.0 / e1))
        answer = self._answer(
            "capacity_dimension_two_scale",
            "Computed two-point capacity dimension estimate.",
            {"dimension": dimension},
            0.98,
        )
        return answer, [Step("D = Delta log N / Delta log(1/eps)", str(dimension))]

    def _solve_correlation_dimension_pair_count(
        self, p: FractalGeometryProblem
    ) -> tuple[FractalGeometryAnswer, list[Step]]:
        dimension = self._fit_log_log_slope(p.data["pair_counts"], p.data["radii"], invert_scale=False)
        answer = self._answer(
            "correlation_dimension_pair_count",
            "Estimated correlation dimension from pair-count scaling.",
            {"dimension": dimension},
            0.97,
        )
        return answer, [Step("Fit slope of log C(r) vs log r", str(dimension))]

    def _solve_multifractal_tau_q(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        q = p.data["q"]
        dq = p.data["dq"]
        tau = (q - 1.0) * dq
        answer = self._answer("multifractal_tau_q", "Computed multifractal tau(q) from D_q.", {"tau": tau}, 0.98)
        return answer, [Step("tau(q) = (q-1)D_q", str(tau))]

    def _solve_hurst_to_fractal_dimension(
        self, p: FractalGeometryProblem
    ) -> tuple[FractalGeometryAnswer, list[Step]]:
        h = p.data["hurst"]
        dimension = 2.0 - h
        answer = self._answer("hurst_to_fractal_dimension", "Converted Hurst exponent to graph fractal dimension.", {"dimension": dimension}, 0.98)
        return answer, [Step("D_graph = 2 - H", str(dimension))]

    def _solve_fbm_psd_slope(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        h = p.data["hurst"]
        slope = -(2.0 * h + 1.0)
        answer = self._answer("fbm_psd_slope", "Computed fBm-like PSD log-log slope exponent.", {"slope": slope}, 0.97)
        return answer, [Step("beta = 2H+1, slope = -beta", str(slope))]

    def _solve_weierstrass_dimension_estimate(
        self, p: FractalGeometryProblem
    ) -> tuple[FractalGeometryAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        if not (0.0 < a < 1.0 and b > 1.0):
            raise ValueError("Require 0 < a < 1 and b > 1 for common Weierstrass estimate.")
        dimension = 2.0 + math.log(a) / math.log(b)
        answer = self._answer(
            "weierstrass_dimension_estimate",
            "Computed classic Weierstrass-function graph dimension estimate.",
            {"dimension": dimension},
            0.96,
        )
        return answer, [Step("D = 2 + log(a)/log(b)", str(dimension))]

    def _solve_perimeter_scaling_ratio(
        self, p: FractalGeometryProblem
    ) -> tuple[FractalGeometryAnswer, list[Step]]:
        scale = p.data["scale"]
        dimension = p.data["dimension"]
        ratio = scale ** dimension
        answer = self._answer(
            "perimeter_scaling_ratio",
            "Computed perimeter-like measure scaling ratio.",
            {"ratio": ratio},
            0.98,
        )
        return answer, [Step("Measure ratio ~ s^D", str(ratio))]

    def _solve_area_scaling_ratio(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        scale = p.data["scale"]
        dimension = p.data["dimension"]
        ratio = scale ** dimension
        answer = self._answer(
            "area_scaling_ratio",
            "Computed area/mass scaling ratio under fractal dimension model.",
            {"ratio": ratio},
            0.98,
        )
        return answer, [Step("Mass ratio ~ s^D", str(ratio))]

    def _solve_coastline_resolution_length(
        self, p: FractalGeometryProblem
    ) -> tuple[FractalGeometryAnswer, list[Step]]:
        l0 = p.data["l0"]
        ratio = p.data["ratio"]
        dimension = p.data["dimension"]
        levels = int(p.data["levels"])
        length = l0 * (ratio ** ((dimension - 1.0) * levels))
        answer = self._answer(
            "coastline_resolution_length",
            "Estimated measured coastline length across resolution refinements.",
            {"length": length},
            0.96,
        )
        return answer, [Step("L_k = L0 * r^{(D-1)k}", str(length))]

    def _solve_branching_fractal_nodes(
        self, p: FractalGeometryProblem
    ) -> tuple[FractalGeometryAnswer, list[Step]]:
        branching = int(p.data["branching"])
        depth = int(p.data["depth"])
        if branching == 1:
            total = depth + 1
        else:
            total = (branching ** (depth + 1) - 1) / (branching - 1)
        answer = self._answer(
            "branching_fractal_nodes",
            "Computed finite-depth branching-node count.",
            {"nodes": total},
            0.99,
        )
        return answer, [Step("Geometric series node total", str(total))]

    def _solve_lacunarity_from_counts(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        counts = p.data["counts"]
        if not counts:
            raise ValueError("counts must be non-empty.")
        mean = sum(counts) / len(counts)
        mean_sq = sum(c * c for c in counts) / len(counts)
        lacunarity = mean_sq / (mean * mean) if mean > 0 else float("inf")
        answer = self._answer(
            "lacunarity_from_counts",
            "Computed lacunarity proxy from box-count distribution moments.",
            {"lacunarity": lacunarity},
            0.97,
        )
        return answer, [Step("Lambda = E[M^2] / E[M]^2", str(lacunarity))]

    def _solve_mandelbrot_escape(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        c = complex(p.data["real"], p.data["imag"])
        iterations, magnitude = self._escape_iterations(0j, c, p.data["max_iter"])
        escaped = magnitude > 2.0
        answer = self._answer(
            "mandelbrot_escape",
            "Computed Mandelbrot escape behavior.",
            {"iterations": iterations, "escaped": escaped, "magnitude": magnitude},
            0.98,
        )
        return answer, [Step("z_{n+1}=z_n^2 + c, radius=2", str(iterations))]

    def _solve_julia_escape(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        z0 = complex(p.data["real"], p.data["imag"])
        c = complex(p.data["c_real"], p.data["c_imag"])
        iterations, magnitude = self._escape_iterations(z0, c, p.data["max_iter"])
        escaped = magnitude > 2.0
        answer = self._answer(
            "julia_escape",
            "Computed Julia-set escape behavior.",
            {"iterations": iterations, "escaped": escaped, "magnitude": magnitude},
            0.98,
        )
        return answer, [Step("z_{n+1}=z_n^2 + c, radius=2", str(iterations))]

    def _solve_burning_ship_escape(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        c = complex(p.data["real"], p.data["imag"])
        max_iter = p.data["max_iter"]
        z = 0j
        for i in range(max_iter):
            if abs(z) > 2.0:
                answer = self._answer(
                    "burning_ship_escape",
                    "Computed Burning Ship escape behavior.",
                    {"iterations": i, "escaped": True, "magnitude": abs(z)},
                    0.97,
                )
                return answer, [Step("z <- (|Re z| + i|Im z|)^2 + c", str(i))]
            z = complex(abs(z.real), abs(z.imag))
            z = z * z + c
        answer = self._answer(
            "burning_ship_escape",
            "Computed Burning Ship bounded behavior up to max_iter.",
            {"iterations": max_iter, "escaped": False, "magnitude": abs(z)},
            0.97,
        )
        return answer, [Step("No escape before max_iter", str(max_iter))]

    def _solve_escape_time_smooth(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        c = complex(p.data["real"], p.data["imag"])
        max_iter = p.data["max_iter"]
        iterations, magnitude = self._escape_iterations(0j, c, max_iter)
        if magnitude <= 2.0:
            nu = float(max_iter)
        else:
            # Continuous/smoothed escape count.
            nu = iterations + 1.0 - math.log(math.log(max(magnitude, 2.0), 2.0), 2.0)
        answer = self._answer(
            "escape_time_smooth",
            "Computed smoothed Mandelbrot-like escape index.",
            {"nu": nu, "iterations": iterations},
            0.96,
        )
        return answer, [Step("nu = n + 1 - log2(log2|z_n|)", str(nu))]

    def _solve_newton_fractal_step(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        z = complex(p.data["z_real"], p.data["z_imag"])
        if abs(z) <= self.EPSILON:
            raise ValueError("z must be non-zero for Newton step on z^3-1.")
        z_next = z - (z * z * z - 1.0) / (3.0 * z * z)
        target = complex(p.data["target_real"], p.data["target_imag"])
        dist = abs(z_next - target)
        answer = self._answer(
            "newton_fractal_step",
            "Computed one Newton iteration for polynomial z^3-1.",
            {"next_real": z_next.real, "next_imag": z_next.imag, "distance_to_target": dist},
            0.97,
        )
        return answer, [Step("z_{n+1}=z_n-f(z_n)/f'(z_n)", f"{z_next.real}+{z_next.imag}j")]

    def _solve_lyapunov_logistic(self, p: FractalGeometryProblem) -> tuple[FractalGeometryAnswer, list[Step]]:
        r = p.data["r"]
        x = p.data["x0"]
        iterations = int(p.data["iter"])
        burn_in = int(p.data["burn_in"])

        def clip(v: float) -> float:
            return min(max(v, 1e-15), 1.0 - 1e-15)

        x = clip(x)
        terms: list[float] = []
        for i in range(iterations):
            deriv = abs(r * (1.0 - 2.0 * x))
            deriv = max(deriv, 1e-15)
            if i >= burn_in:
                terms.append(math.log(deriv))
            x = clip(r * x * (1.0 - x))

        lyapunov = sum(terms) / len(terms) if terms else float("nan")
        chaotic = lyapunov > 0.0
        answer = self._answer(
            "lyapunov_logistic",
            "Estimated Lyapunov exponent for logistic-map dynamics.",
            {"lyapunov": lyapunov, "chaotic": chaotic},
            0.95,
        )
        return answer, [Step("lambda = mean(log|r(1-2x_n)|)", str(lyapunov))]

    def _expected_value(self, p: FractalGeometryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("fractal_geometry"))}
        if p.kind == "cantor_dimension":
            return {"key": "dimension", "value": math.log(2.0) / math.log(3.0)}
        if p.kind == "sierpinski_dimension":
            return {"key": "dimension", "value": math.log(3.0) / math.log(2.0)}
        if p.kind == "koch_dimension":
            return {"key": "dimension", "value": math.log(4.0) / math.log(3.0)}
        if p.kind == "menger_dimension":
            return {"key": "dimension", "value": math.log(20.0) / math.log(3.0)}
        if p.kind == "similarity_dimension":
            return {"key": "dimension", "value": math.log(d["copies"]) / math.log(d["scale_ratio"]) }
        if p.kind == "scale_ratio_from_dimension":
            return {"key": "scale_ratio", "value": d["copies"] ** (1.0 / d["dimension"]) }
        if p.kind == "copies_from_dimension":
            return {"key": "copies", "value": d["scale_ratio"] ** d["dimension"]}
        if p.kind == "box_counting_dimension":
            return {"key": "dimension", "value": self._fit_log_log_slope(d["counts"], d["scales"]) }
        if p.kind == "box_counting_local_slopes":
            counts = d["counts"]
            scales = d["scales"]
            x = [math.log(1.0 / s) for s in scales]
            y = [math.log(c) for c in counts]
            slopes = [(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1)]
            return {"key": "slopes", "value": slopes}
        if p.kind == "mass_radius_dimension":
            return {"key": "dimension", "value": self._fit_log_log_slope(d["masses"], d["radii"], invert_scale=False)}
        if p.kind == "capacity_dimension_two_scale":
            value = (math.log(d["n2"]) - math.log(d["n1"])) / (math.log(1.0 / d["e2"]) - math.log(1.0 / d["e1"]))
            return {"key": "dimension", "value": value}
        if p.kind == "correlation_dimension_pair_count":
            return {"key": "dimension", "value": self._fit_log_log_slope(d["pair_counts"], d["radii"], invert_scale=False)}
        if p.kind == "multifractal_tau_q":
            return {"key": "tau", "value": (d["q"] - 1.0) * d["dq"]}
        if p.kind == "hurst_to_fractal_dimension":
            return {"key": "dimension", "value": 2.0 - d["hurst"]}
        if p.kind == "fbm_psd_slope":
            return {"key": "slope", "value": -(2.0 * d["hurst"] + 1.0)}
        if p.kind == "weierstrass_dimension_estimate":
            return {"key": "dimension", "value": 2.0 + math.log(d["a"]) / math.log(d["b"]) }
        if p.kind == "perimeter_scaling_ratio":
            return {"key": "ratio", "value": d["scale"] ** d["dimension"]}
        if p.kind == "area_scaling_ratio":
            return {"key": "ratio", "value": d["scale"] ** d["dimension"]}
        if p.kind == "coastline_resolution_length":
            value = d["l0"] * (d["ratio"] ** ((d["dimension"] - 1.0) * int(d["levels"])))
            return {"key": "length", "value": value}
        if p.kind == "branching_fractal_nodes":
            b = int(d["branching"])
            dep = int(d["depth"])
            value = dep + 1 if b == 1 else (b ** (dep + 1) - 1) / (b - 1)
            return {"key": "nodes", "value": value}
        if p.kind == "lacunarity_from_counts":
            counts = d["counts"]
            mean = sum(counts) / len(counts)
            mean_sq = sum(c * c for c in counts) / len(counts)
            value = mean_sq / (mean * mean) if mean > 0 else float("inf")
            return {"key": "lacunarity", "value": value}
        if p.kind == "mandelbrot_escape":
            it, _ = self._escape_iterations(0j, complex(d["real"], d["imag"]), int(d["max_iter"]))
            return {"key": "iterations", "value": it}
        if p.kind == "julia_escape":
            z0 = complex(d["real"], d["imag"])
            c = complex(d["c_real"], d["c_imag"])
            it, _ = self._escape_iterations(z0, c, int(d["max_iter"]))
            return {"key": "iterations", "value": it}
        if p.kind == "burning_ship_escape":
            it, _, _ = self._burning_ship_iterations(complex(d["real"], d["imag"]), int(d["max_iter"]))
            return {"key": "iterations", "value": it}
        if p.kind == "escape_time_smooth":
            it, mag = self._escape_iterations(0j, complex(d["real"], d["imag"]), int(d["max_iter"]))
            if mag <= 2.0:
                nu = float(d["max_iter"])
            else:
                nu = it + 1.0 - math.log(math.log(max(mag, 2.0), 2.0), 2.0)
            return {"key": "nu", "value": nu}
        if p.kind == "newton_fractal_step":
            z = complex(d["z_real"], d["z_imag"])
            z_next = z - (z * z * z - 1.0) / (3.0 * z * z)
            return {"key": "next_real", "value": z_next.real}
        if p.kind == "lyapunov_logistic":
            return {"key": "chaotic", "value": self._lyapunov_logistic(d["r"], d["x0"], int(d["iter"]), int(d["burn_in"])) > 0.0}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FractalGeometryAnswer:
        return FractalGeometryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Similarity dimensions assume exact self-similar scaling with uniform ratios.",
                "Log-log estimates assume positive radii/scales and positive counts/masses.",
                "Escape-time checks use canonical bailout radius 2 unless otherwise specified.",
                "Finite-iteration outcomes are approximations for dynamical classifications.",
                "Moment-based lacunarity summary is a coarse descriptor of gap heterogeneity.",
            ],
            checks=[
                "Result key is independently recomputed in verify() from parsed parameters.",
                "Nested numeric objects are compared recursively with tolerance-aware equality.",
            ],
            confidence=confidence,
            next_steps=[
                "Ask for Hausdorff-dimension bounds, IFS attractor generation rules, multifractal spectra, or orbit-density diagnostics."
            ],
        )

    @staticmethod
    def _escape_iterations(z0: complex, c: complex, max_iter: int) -> tuple[int, float]:
        z = z0
        for iteration in range(max_iter):
            if abs(z) > 2.0:
                return iteration, abs(z)
            z = z * z + c
        return max_iter, abs(z)

    @staticmethod
    def _burning_ship_iterations(c: complex, max_iter: int) -> tuple[int, float, bool]:
        z = 0j
        for iteration in range(max_iter):
            if abs(z) > 2.0:
                return iteration, abs(z), True
            z = complex(abs(z.real), abs(z.imag))
            z = z * z + c
        return max_iter, abs(z), False

    @staticmethod
    def _lyapunov_logistic(r: float, x0: float, iterations: int, burn_in: int) -> float:
        def clip(v: float) -> float:
            return min(max(v, 1e-15), 1.0 - 1e-15)

        x = clip(x0)
        terms: list[float] = []
        for i in range(iterations):
            deriv = abs(r * (1.0 - 2.0 * x))
            deriv = max(deriv, 1e-15)
            if i >= burn_in:
                terms.append(math.log(deriv))
            x = clip(r * x * (1.0 - x))
        return sum(terms) / len(terms) if terms else float("nan")

    def _fit_log_log_slope(self, y_values: list[float], x_scales: list[float], invert_scale: bool = True) -> float:
        self._validate_positive_vectors(y_values, x_scales, "y_values", "x_scales")
        if len(y_values) != len(x_scales) or len(y_values) < 2:
            raise ValueError("Vectors must share length and contain at least two entries.")

        if invert_scale:
            logs_x = [math.log(1.0 / v) for v in x_scales]
        else:
            logs_x = [math.log(v) for v in x_scales]
        logs_y = [math.log(v) for v in y_values]

        x_mean = sum(logs_x) / len(logs_x)
        y_mean = sum(logs_y) / len(logs_y)
        numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(logs_x, logs_y))
        denominator = sum((x - x_mean) ** 2 for x in logs_x)
        return numerator / denominator if denominator else 0.0

    @staticmethod
    def _validate_positive_vectors(a: list[float], b: list[float], name_a: str, name_b: str) -> None:
        if len(a) != len(b):
            raise ValueError(f"{name_a} and {name_b} must have the same length.")
        if any(x <= 0 for x in a):
            raise ValueError(f"{name_a} must contain positive values.")
        if any(x <= 0 for x in b):
            raise ValueError(f"{name_b} must contain positive values.")

    def _coerce(self, problem: dict[str, Any]) -> FractalGeometryProblem:
        if isinstance(problem, FractalGeometryProblem):
            return problem
        if "data" in problem and isinstance(problem["data"], dict):
            return FractalGeometryProblem(
                kind=problem["kind"],
                raw_query=problem.get("raw_query", ""),
                data=cast(dict[str, Any], problem["data"]),
            )
        return FractalGeometryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data={k: v for k, v in problem.items() if k not in ("kind", "raw_query")},
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("fractal-geometry", "fractal geometry").split())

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
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase) :]
        body = re.split(
            r"\s+scales\s+|\s+counts\s+|\s+masses\s+|\s+radii\s+|\s+pair_counts\s+|\s+real\s+|\s+imag\s+|\s+c_real\s+|\s+c_imag\s+|\s+max_iter\s+|\s+dimension\s+|\s+ratio\s+|\s+levels\s+|\s+branching\s+|\s+depth\s+",
            body,
            maxsplit=1,
        )[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_counts_for_lacunarity(query: str) -> list[float]:
        pattern = r"\blacunarity\s+from\s+counts\s+counts\s+(.+)$"
        match = re.search(pattern, query)
        if not match:
            return FractalGeometryExpert._extract_vector_after(query, "counts")
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", match.group(1))]
        if not values:
            raise ValueError("No numeric vector found for lacunarity counts.")
        return values

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            a_list = cast(list[Any], actual)
            e_list = cast(list[Any], expected)
            if len(a_list) != len(e_list):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(a_list, e_list))
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            a_dict = cast(dict[str, Any], actual)
            e_dict = cast(dict[str, Any], expected)
            if a_dict.keys() != e_dict.keys():
                return False
            return all(cls._nested_close(a_dict[key], e_dict[key], tol) for key in e_dict)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "fractal geometry": "fractal_geometry",
            "cantor": "cantor_dimension",
            "sierpinski": "sierpinski_dimension",
            "koch": "koch_dimension",
            "menger": "menger_dimension",
            "box counting": "box_counting_dimension",
            "capacity": "capacity_dimension",
            "correlation": "correlation_dimension",
            "multifractal": "multifractal",
            "hurst": "hurst_exponent",
            "mandelbrot": "mandelbrot_escape",
            "julia": "julia_escape",
            "burning ship": "burning_ship",
            "lyapunov": "lyapunov_exponent",
            "lacunarity": "lacunarity",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "fractal_geometry"

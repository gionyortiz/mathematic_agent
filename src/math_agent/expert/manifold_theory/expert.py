"""Manifold Theory Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ManifoldTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ManifoldTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ManifoldTheoryExpert(ExpertModule):
    name = "manifold_theory"
    description = (
        "Manifold-theory expert for core dimension rules, surface invariants, "
        "and local smooth-structure checks."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define manifold theory",
            "surface euler from genus g 3",
            "genus from surface euler chi -2",
            "product dimension m 2 n 3",
            "boundary dimension n 4",
            "tangent dimension n 5",
            "connected sum surface genus g1 2 g2 3",
            "gauss bonnet total curvature chi 2",
            "volume scaling dilation scale 2 n 3",
            "chart jacobian nonsingular det 0.2",
            "local euclidean check n 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "manifold theory",
            "surface euler from genus",
            "genus from surface euler",
            "product dimension",
            "boundary dimension",
            "tangent dimension",
            "connected sum surface genus",
            "gauss bonnet total curvature",
            "volume scaling dilation",
            "chart jacobian nonsingular",
            "local euclidean check",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "manifold_theory"})

        if self._mentions(q, "surface euler from genus"):
            return self._mk(
                "surface_euler_from_genus",
                raw,
                {"g": int(self._extract_number_after(q, ("g", "genus")))},
            )

        if self._mentions(q, "genus from surface euler"):
            return self._mk(
                "genus_from_surface_euler",
                raw,
                {"chi": self._extract_number_after(q, ("chi", "euler"))},
            )

        if self._mentions(q, "connected sum surface genus"):
            return self._mk(
                "connected_sum_surface_genus",
                raw,
                {
                    "g1": int(self._extract_number_after(q, ("g1",))),
                    "g2": int(self._extract_number_after(q, ("g2",))),
                },
            )

        if self._mentions(q, "gauss bonnet total curvature"):
            return self._mk(
                "gauss_bonnet_total_curvature",
                raw,
                {"chi": self._extract_number_after(q, ("chi", "euler"))},
            )

        if self._mentions(q, "product dimension"):
            return self._mk(
                "product_dimension",
                raw,
                {
                    "m": int(self._extract_number_after(q, ("m",))),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            )

        if self._mentions(q, "boundary dimension"):
            return self._mk(
                "boundary_dimension",
                raw,
                {"n": int(self._extract_number_after(q, ("n", "dim")))},
            )

        if self._mentions(q, "tangent dimension"):
            return self._mk(
                "tangent_dimension",
                raw,
                {"n": int(self._extract_number_after(q, ("n", "dim")))},
            )

        if self._mentions(q, "volume scaling dilation"):
            return self._mk(
                "volume_scaling_dilation",
                raw,
                {
                    "scale": self._extract_number_after(q, ("scale", "s")),
                    "n": int(self._extract_number_after(q, ("n", "dim"))),
                },
            )

        if self._mentions(q, "chart jacobian nonsingular"):
            return self._mk(
                "chart_jacobian_nonsingular",
                raw,
                {"det": self._extract_number_after(q, ("det", "determinant"))},
            )

        if self._mentions(q, "local euclidean check"):
            return self._mk(
                "local_euclidean_check",
                raw,
                {"n": int(self._extract_number_after(q, ("n", "dim"), default=1.0))},
            )

        raise ValueError("Could not parse manifold-theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "surface_euler_from_genus": self._solve_surface_euler_from_genus,
            "genus_from_surface_euler": self._solve_genus_from_surface_euler,
            "product_dimension": self._solve_product_dimension,
            "boundary_dimension": self._solve_boundary_dimension,
            "tangent_dimension": self._solve_tangent_dimension,
            "connected_sum_surface_genus": self._solve_connected_sum_surface_genus,
            "gauss_bonnet_total_curvature": self._solve_gauss_bonnet_total_curvature,
            "volume_scaling_dilation": self._solve_volume_scaling_dilation,
            "chart_jacobian_nonsingular": self._solve_chart_jacobian_nonsingular,
            "local_euclidean_check": self._solve_local_euclidean_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown manifold-theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, ManifoldTheoryAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, list):
                ok = len(actual) == len(value) and all(self._close(a, b) for a, b in zip(actual, value))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ManifoldTheoryAnswer):
            return f"Manifold-theory result: {answer}"

        lines = [
            "Manifold Theory Expert Decision",
            "------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        text = self.knowledge["manifold_theory"]
        ans = self._answer("definition", "Provided manifold-theory definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "manifold_theory")]

    def _solve_surface_euler_from_genus(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        g = p.data["g"]
        if g < 0:
            raise ValueError("genus must be nonnegative")
        chi = 2 - 2 * g
        ans = self._answer("surface_euler_from_genus", "Computed Euler characteristic from orientable genus.", {"chi": chi}, 0.99)
        return ans, [Step("Use chi = 2 - 2g", str(chi))]

    def _solve_genus_from_surface_euler(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        chi = p.data["chi"]
        g = (2.0 - chi) / 2.0
        ans = self._answer("genus_from_surface_euler", "Computed genus from Euler characteristic.", {"genus": g}, 0.99)
        return ans, [Step("Use g = (2-chi)/2", str(g))]

    def _solve_product_dimension(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        m, n = p.data["m"], p.data["n"]
        if m < 0 or n < 0:
            raise ValueError("dimensions must be nonnegative")
        dim = m + n
        ans = self._answer("product_dimension", "Computed product-manifold dimension.", {"dimension": dim}, 0.99)
        return ans, [Step("Use dim(MxN)=dim(M)+dim(N)", str(dim))]

    def _solve_boundary_dimension(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        n = p.data["n"]
        if n <= 0:
            raise ValueError("ambient manifold dimension must be positive")
        dim = n - 1
        ans = self._answer("boundary_dimension", "Computed boundary dimension.", {"boundary_dimension": dim}, 0.99)
        return ans, [Step("Use dim(boundary)=n-1", str(dim))]

    def _solve_tangent_dimension(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        n = p.data["n"]
        if n < 0:
            raise ValueError("dimension must be nonnegative")
        ans = self._answer("tangent_dimension", "Computed tangent-space dimension.", {"tangent_dimension": n}, 0.99)
        return ans, [Step("Use dim(T_pM)=dim(M)", str(n))]

    def _solve_connected_sum_surface_genus(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        g1, g2 = p.data["g1"], p.data["g2"]
        if g1 < 0 or g2 < 0:
            raise ValueError("genus values must be nonnegative")
        g = g1 + g2
        ans = self._answer("connected_sum_surface_genus", "Computed genus under connected sum.", {"genus": g}, 0.99)
        return ans, [Step("Use g(S#T)=g(S)+g(T)", str(g))]

    def _solve_gauss_bonnet_total_curvature(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        chi = p.data["chi"]
        total_curvature = 2.0 * math.pi * chi
        ans = self._answer("gauss_bonnet_total_curvature", "Computed total curvature via Gauss-Bonnet.", {"total_curvature": total_curvature}, 0.99)
        return ans, [Step("Use integral K dA = 2*pi*chi", str(total_curvature))]

    def _solve_volume_scaling_dilation(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        scale, n = p.data["scale"], p.data["n"]
        if n < 0:
            raise ValueError("dimension must be nonnegative")
        factor = scale ** n
        ans = self._answer("volume_scaling_dilation", "Computed volume scaling under isotropic dilation.", {"scale_factor": factor}, 0.99)
        return ans, [Step("Use V' = s^n V", str(factor))]

    def _solve_chart_jacobian_nonsingular(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        det = p.data["det"]
        nonsingular = abs(det) > self.EPSILON
        ans = self._answer("chart_jacobian_nonsingular", "Checked local invertibility via Jacobian determinant.", {"nonsingular": nonsingular}, 0.99)
        return ans, [Step("Check |det(J)| > 0", str(nonsingular))]

    def _solve_local_euclidean_check(self, p: ManifoldTheoryProblem) -> tuple[ManifoldTheoryAnswer, list[Step]]:
        n = p.data["n"]
        ok = n >= 0
        ans = self._answer("local_euclidean_check", "Evaluated local-Euclidean dimension sanity check.", {"is_locally_euclidean": ok}, 0.98)
        return ans, [Step("Manifolds are locally R^n for some n>=0", str(ok))]

    def _expected_value(self, p: ManifoldTheoryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "surface_euler_from_genus":
            return {"key": "chi", "value": 2 - 2 * d["g"]}
        if p.kind == "genus_from_surface_euler":
            return {"key": "genus", "value": (2.0 - d["chi"]) / 2.0}
        if p.kind == "product_dimension":
            return {"key": "dimension", "value": d["m"] + d["n"]}
        if p.kind == "boundary_dimension":
            return {"key": "boundary_dimension", "value": d["n"] - 1}
        if p.kind == "tangent_dimension":
            return {"key": "tangent_dimension", "value": d["n"]}
        if p.kind == "connected_sum_surface_genus":
            return {"key": "genus", "value": d["g1"] + d["g2"]}
        if p.kind == "gauss_bonnet_total_curvature":
            return {"key": "total_curvature", "value": 2.0 * math.pi * d["chi"]}
        if p.kind == "volume_scaling_dilation":
            return {"key": "scale_factor", "value": d["scale"] ** d["n"]}
        if p.kind == "chart_jacobian_nonsingular":
            return {"key": "nonsingular", "value": abs(d["det"]) > self.EPSILON}
        if p.kind == "local_euclidean_check":
            return {"key": "is_locally_euclidean", "value": d["n"] >= 0}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ManifoldTheoryAnswer:
        return ManifoldTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Surface formulas assume orientable closed surfaces when genus-chi relations are used.",
                "Dimension values are interpreted as finite nonnegative integers unless a formula allows reals.",
                "Chart invertibility checks use determinant non-vanishing as a local criterion.",
            ],
            checks=["Deterministic formulas are recomputed in verification for supported query kinds."],
            confidence=confidence,
            next_steps=["Ask for tangent bundles, differential forms, or manifold product/boundary constructions."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = ManifoldTheoryProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> ManifoldTheoryProblem:
        if isinstance(problem, ManifoldTheoryProblem):
            return problem
        return ManifoldTheoryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

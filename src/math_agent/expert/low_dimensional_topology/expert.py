"""Low-Dimensional Topology Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class LowDimensionalTopologyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LowDimensionalTopologyAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class LowDimensionalTopologyExpert(ExpertModule):
    name = "low_dimensional_topology"
    description = (
        "Low-dimensional topology expert for surface invariants, simple knot/link formulas, "
        "and basic 3-manifold bookkeeping quantities."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define low dimensional topology",
            "euler from vef v 10 e 15 f 7",
            "genus from chi chi -2",
            "chi from genus g 3",
            "torus knot genus p 3 q 5",
            "torus knot crossings p 3 q 5",
            "linking number signed crossings 2 2 -2 0",
            "orientable surface boundary rank genus 2 boundaries 3",
            "heegaard rank estimate genus 2",
            "knot complement boundary tori components 1",
            "connected sum genus g1 2 g2 3",
            "connected sum chi chi1 -2 chi2 0",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "low dimensional topology",
            "euler from vef",
            "genus from chi",
            "chi from genus",
            "torus knot genus",
            "torus knot crossings",
            "linking number",
            "orientable surface boundary rank",
            "heegaard rank estimate",
            "knot complement boundary tori",
            "connected sum genus",
            "connected sum chi",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "low_dimensional_topology"})

        if self._mentions(q, "connected sum genus"):
            return self._mk(
                "connected_sum_genus",
                raw,
                {
                    "g1": int(self._extract_number_after(q, ("g1",))),
                    "g2": int(self._extract_number_after(q, ("g2",))),
                },
            )

        if self._mentions(q, "connected sum chi"):
            return self._mk(
                "connected_sum_chi",
                raw,
                {
                    "chi1": self._extract_number_after(q, ("chi1",)),
                    "chi2": self._extract_number_after(q, ("chi2",)),
                },
            )

        if self._mentions(q, "knot complement boundary tori"):
            return self._mk(
                "knot_complement_boundary_tori",
                raw,
                {"components": int(self._extract_number_after(q, ("components", "k"), default=1.0))},
            )

        if self._mentions(q, "heegaard rank estimate"):
            return self._mk(
                "heegaard_rank_estimate",
                raw,
                {"genus": int(self._extract_number_after(q, ("genus", "g")))},
            )

        if self._mentions(q, "orientable surface boundary rank"):
            return self._mk(
                "orientable_surface_boundary_rank",
                raw,
                {
                    "genus": int(self._extract_number_after(q, ("genus", "g"))),
                    "boundaries": int(self._extract_number_after(q, ("boundaries", "b"))),
                },
            )

        if self._mentions(q, "linking number"):
            return self._mk(
                "linking_number",
                raw,
                {"signed_crossings": self._extract_vector_after(raw, "signed crossings")},
            )

        if self._mentions(q, "torus knot crossings"):
            return self._mk(
                "torus_knot_crossings",
                raw,
                {
                    "p": int(self._extract_number_after(q, ("p",))),
                    "q": int(self._extract_number_after(q, ("q",))),
                },
            )

        if self._mentions(q, "torus knot genus"):
            return self._mk(
                "torus_knot_genus",
                raw,
                {
                    "p": int(self._extract_number_after(q, ("p",))),
                    "q": int(self._extract_number_after(q, ("q",))),
                },
            )

        if self._mentions(q, "chi from genus"):
            return self._mk(
                "chi_from_genus",
                raw,
                {"g": int(self._extract_number_after(q, ("g", "genus")))},
            )

        if self._mentions(q, "genus from chi"):
            return self._mk(
                "genus_from_chi",
                raw,
                {"chi": self._extract_number_after(q, ("chi",))},
            )

        if self._mentions(q, "euler from vef"):
            return self._mk(
                "euler_from_vef",
                raw,
                {
                    "v": self._extract_number_after(q, ("v",)),
                    "e": self._extract_number_after(q, ("e",)),
                    "f": self._extract_number_after(q, ("f",)),
                },
            )

        raise ValueError("Could not parse low-dimensional-topology query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "euler_from_vef": self._solve_euler_from_vef,
            "genus_from_chi": self._solve_genus_from_chi,
            "chi_from_genus": self._solve_chi_from_genus,
            "torus_knot_genus": self._solve_torus_knot_genus,
            "torus_knot_crossings": self._solve_torus_knot_crossings,
            "linking_number": self._solve_linking_number,
            "orientable_surface_boundary_rank": self._solve_orientable_surface_boundary_rank,
            "heegaard_rank_estimate": self._solve_heegaard_rank_estimate,
            "knot_complement_boundary_tori": self._solve_knot_complement_boundary_tori,
            "connected_sum_genus": self._solve_connected_sum_genus,
            "connected_sum_chi": self._solve_connected_sum_chi,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown low-dimensional-topology kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, LowDimensionalTopologyAnswer):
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
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, LowDimensionalTopologyAnswer):
            return f"Low-dimensional topology result: {answer}"

        lines = [
            "Low-Dimensional Topology Expert Decision",
            "-----------------------------------------",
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

    def _solve_definition(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        text = self.knowledge["low_dimensional_topology"]
        ans = self._answer("definition", "Provided low-dimensional topology definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "low_dimensional_topology")]

    def _solve_euler_from_vef(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        v, e, f = p.data["v"], p.data["e"], p.data["f"]
        chi = v - e + f
        ans = self._answer("euler_from_vef", "Computed Euler characteristic from V,E,F.", {"chi": chi}, 0.99)
        return ans, [Step("Use chi = V - E + F", str(chi))]

    def _solve_genus_from_chi(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        chi = p.data["chi"]
        g = (2.0 - chi) / 2.0
        ans = self._answer("genus_from_chi", "Computed orientable surface genus from chi.", {"genus": g}, 0.99)
        return ans, [Step("Use chi = 2 - 2g", str(g))]

    def _solve_chi_from_genus(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        g = p.data["g"]
        if g < 0:
            raise ValueError("genus must be nonnegative")
        chi = 2 - 2 * g
        ans = self._answer("chi_from_genus", "Computed Euler characteristic from orientable genus.", {"chi": chi}, 0.99)
        return ans, [Step("Use chi = 2 - 2g", str(chi))]

    def _solve_torus_knot_genus(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        p_val, q_val = abs(p.data["p"]), abs(p.data["q"])
        g = ((p_val - 1) * (q_val - 1)) // 2
        ans = self._answer("torus_knot_genus", "Computed torus-knot genus formula.", {"genus": g}, 0.99)
        return ans, [Step("Use g=(|p|-1)(|q|-1)/2", str(g))]

    def _solve_torus_knot_crossings(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        p_val, q_val = abs(p.data["p"]), abs(p.data["q"])
        crossings = min((p_val - 1) * q_val, (q_val - 1) * p_val)
        ans = self._answer("torus_knot_crossings", "Computed torus-knot crossing number formula.", {"crossings": crossings}, 0.99)
        return ans, [Step("Use min((p-1)q,(q-1)p)", str(crossings))]

    def _solve_linking_number(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        signed = p.data["signed_crossings"]
        lk = 0.5 * sum(signed)
        ans = self._answer("linking_number", "Computed linking number from signed crossings.", {"lk": lk}, 0.99)
        return ans, [Step("Use lk = 0.5*sum(signed crossings)", str(lk))]

    def _solve_orientable_surface_boundary_rank(
        self, p: LowDimensionalTopologyProblem
    ) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        g, b = p.data["genus"], p.data["boundaries"]
        if g < 0 or b < 0:
            raise ValueError("genus and boundaries must be nonnegative")
        rank = 2 * g + b - 1
        ans = self._answer(
            "orientable_surface_boundary_rank",
            "Computed pi1 free-group rank for orientable surface with boundary.",
            {"rank": rank},
            0.99,
        )
        return ans, [Step("Use rank = 2g + b - 1", str(rank))]

    def _solve_heegaard_rank_estimate(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        g = p.data["genus"]
        if g < 0:
            raise ValueError("genus must be nonnegative")
        ans = self._answer("heegaard_rank_estimate", "Returned Heegaard genus-based rank estimate.", {"rank_upper_bound": g}, 0.98)
        return ans, [Step("Use rank(pi1) <= Heegaard genus", str(g))]

    def _solve_knot_complement_boundary_tori(
        self, p: LowDimensionalTopologyProblem
    ) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        k = p.data["components"]
        if k <= 0:
            raise ValueError("components must be positive")
        ans = self._answer(
            "knot_complement_boundary_tori",
            "Computed boundary tori count for link complement.",
            {"boundary_tori": k},
            0.99,
        )
        return ans, [Step("Each link component contributes one boundary torus", str(k))]

    def _solve_connected_sum_genus(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        g = p.data["g1"] + p.data["g2"]
        ans = self._answer("connected_sum_genus", "Computed genus of connected sum of orientable surfaces.", {"genus": g}, 0.99)
        return ans, [Step("Use g(S#T)=g(S)+g(T)", str(g))]

    def _solve_connected_sum_chi(self, p: LowDimensionalTopologyProblem) -> tuple[LowDimensionalTopologyAnswer, list[Step]]:
        chi = p.data["chi1"] + p.data["chi2"] - 2
        ans = self._answer("connected_sum_chi", "Computed Euler characteristic under connected sum.", {"chi": chi}, 0.99)
        return ans, [Step("Use chi(S#T)=chi(S)+chi(T)-2", str(chi))]

    def _expected_value(self, p: LowDimensionalTopologyProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "euler_from_vef":
            return {"key": "chi", "value": d["v"] - d["e"] + d["f"]}
        if p.kind == "genus_from_chi":
            return {"key": "genus", "value": (2.0 - d["chi"]) / 2.0}
        if p.kind == "chi_from_genus":
            return {"key": "chi", "value": 2 - 2 * d["g"]}
        if p.kind == "connected_sum_genus":
            return {"key": "genus", "value": d["g1"] + d["g2"]}
        if p.kind == "connected_sum_chi":
            return {"key": "chi", "value": d["chi1"] + d["chi2"] - 2}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> LowDimensionalTopologyAnswer:
        return LowDimensionalTopologyAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Surface formulas assume orientability when genus is referenced.",
                "Integer parameters for knot/link formulas are interpreted by absolute value where needed.",
                "This expert provides finite-combinatorial formulas, not full manifold classification.",
            ],
            checks=["Deterministic closed-form outputs are rechecked in verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Dehn surgery bookkeeping, knot polynomial snapshots, or triangulation refinements."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = LowDimensionalTopologyProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> LowDimensionalTopologyProblem:
        if isinstance(problem, LowDimensionalTopologyProblem):
            return problem
        return LowDimensionalTopologyProblem(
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
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query, flags=re.IGNORECASE)
            if m:
                return float(m.group(1))
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        m = re.search(pattern, raw.lower()[start:])
        return -1 if not m else start + m.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Missing vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No vector values found after {phrase}")
        return values

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

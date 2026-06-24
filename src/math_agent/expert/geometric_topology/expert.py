"""Geometric Topology Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GeometricTopologyProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GeometricTopologyAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GeometricTopologyExpert(ExpertModule):
    name = "geometric_topology"
    description = (
        "Geometric topology expert for surface invariants, torus knots, and core definitions "
        "in knot and 3-manifold topology."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define geometric topology",
            "surface euler from genus g 2",
            "surface genus from euler chi -2",
            "torus knot crossing number p 3 q 5",
            "knot vs link",
            "connected sum definition",
            "dehn surgery definition",
            "hyperbolic knot definition",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "geometric topology",
            "knot",
            "link",
            "genus",
            "euler",
            "torus knot",
            "connected sum",
            "dehn surgery",
            "hyperbolic knot",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "surface euler from genus"):
            g = int(self._extract_number_after(q, ("g", "genus")))
            return self._mk("surface_euler_from_genus", raw, {"genus": g})

        if self._mentions(q, "surface genus from euler"):
            chi = int(self._extract_number_after(q, ("chi", "euler")))
            return self._mk("surface_genus_from_euler", raw, {"chi": chi})

        if self._mentions(q, "torus knot crossing number"):
            p = int(self._extract_positive_number_after(q, ("p",)))
            qv = int(self._extract_positive_number_after(q, ("q",)))
            return self._mk("torus_knot_crossing_number", raw, {"p": p, "q": qv})

        if self._mentions(q, "knot vs link"):
            return self._mk("knot_vs_link_definition", raw, {})

        if self._mentions(q, "connected sum"):
            return self._mk("connected_sum_definition", raw, {})

        if self._mentions(q, "dehn surgery"):
            return self._mk("dehn_surgery_definition", raw, {})

        if self._mentions(q, "hyperbolic knot"):
            return self._mk("hyperbolic_knot_definition", raw, {})

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse geometric topology query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "surface_euler_from_genus": self._solve_surface_euler_from_genus,
            "surface_genus_from_euler": self._solve_surface_genus_from_euler,
            "torus_knot_crossing_number": self._solve_torus_knot_crossing_number,
            "knot_vs_link_definition": self._solve_knot_vs_link_definition,
            "connected_sum_definition": self._solve_connected_sum_definition,
            "dehn_surgery_definition": self._solve_dehn_surgery_definition,
            "hyperbolic_knot_definition": self._solve_hyperbolic_knot_definition,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown geometric topology kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GeometricTopologyAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, float):
                ok = math.isclose(float(actual), float(value), rel_tol=1e-8, abs_tol=1e-8)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GeometricTopologyAnswer):
            return f"Geometric topology result: {answer}"

        lines = [
            "Geometric Topology Expert Decision",
            "----------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for idx, step in enumerate(steps, 1):
            lines.append(f"  {idx}. {step}")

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

    def _solve_definition(self, p: GeometricTopologyProblem) -> tuple[GeometricTopologyAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["geometric_topology"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_surface_euler_from_genus(self, p: GeometricTopologyProblem) -> tuple[GeometricTopologyAnswer, list[Step]]:
        g = p.data["genus"]
        if g < 0:
            raise ValueError("Genus must be nonnegative.")
        chi = 2 - 2 * g
        answer = self._answer("euler_characteristic", "Computed Euler characteristic from genus.", {"chi": chi}, 0.99)
        return answer, [Step("Apply formula chi = 2 - 2g", str(chi))]

    def _solve_surface_genus_from_euler(self, p: GeometricTopologyProblem) -> tuple[GeometricTopologyAnswer, list[Step]]:
        chi = p.data["chi"]
        numerator = 2 - chi
        if numerator % 2 != 0:
            raise ValueError("For closed orientable surfaces, 2-chi must be even.")
        g = numerator // 2
        if g < 0:
            raise ValueError("Computed genus is negative; input chi is invalid for closed orientable surface.")
        answer = self._answer("genus", "Computed genus from Euler characteristic.", {"genus": g}, 0.99)
        return answer, [Step("Rearrange g = (2 - chi)/2", str(g))]

    def _solve_torus_knot_crossing_number(self, p: GeometricTopologyProblem) -> tuple[GeometricTopologyAnswer, list[Step]]:
        p_val = p.data["p"]
        q_val = p.data["q"]
        if math.gcd(p_val, q_val) != 1:
            raise ValueError("Torus knot T(p,q) requires gcd(p,q)=1; otherwise it is a link.")
        if p_val <= 1 or q_val <= 1:
            raise ValueError("Require p,q > 1 for nontrivial torus knot crossing formula.")
        crossing = min((p_val - 1) * q_val, (q_val - 1) * p_val)
        answer = self._answer("torus_knot", "Computed crossing number for torus knot.", {"crossing_number": crossing}, 0.98)
        return answer, [Step("Use c(T(p,q)) = min((p-1)q,(q-1)p)", str(crossing))]

    def _solve_knot_vs_link_definition(self, p: GeometricTopologyProblem) -> tuple[GeometricTopologyAnswer, list[Step]]:
        knot_def = self.knowledge["knot"]
        link_def = self.knowledge["link"]
        answer = self._answer(
            "knot_vs_link",
            "Provided distinction between knot and link.",
            {"knot": knot_def, "link": link_def},
            0.97,
        )
        return answer, [Step("Knot has one component; link may have multiple", "component count distinction")]

    def _solve_connected_sum_definition(self, p: GeometricTopologyProblem) -> tuple[GeometricTopologyAnswer, list[Step]]:
        definition = self.knowledge["connected_sum"]
        answer = self._answer("connected_sum", "Provided connected sum definition.", {"definition": definition}, 0.96)
        return answer, [Step("State gluing construction", definition)]

    def _solve_dehn_surgery_definition(self, p: GeometricTopologyProblem) -> tuple[GeometricTopologyAnswer, list[Step]]:
        definition = self.knowledge["dehn_surgery"]
        answer = self._answer("dehn_surgery", "Provided Dehn surgery definition.", {"definition": definition}, 0.96)
        return answer, [Step("State torus cut-and-glue operation", definition)]

    def _solve_hyperbolic_knot_definition(self, p: GeometricTopologyProblem) -> tuple[GeometricTopologyAnswer, list[Step]]:
        definition = self.knowledge["hyperbolic_knot"]
        answer = self._answer("hyperbolic_knot", "Provided hyperbolic knot definition.", {"definition": definition}, 0.96)
        return answer, [Step("Use hyperbolic structure on knot complement", definition)]

    def _expected_value(self, p: GeometricTopologyProblem) -> dict[str, Any]:
        if p.kind == "definition":
            topic = p.data["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["geometric_topology"])}
        if p.kind == "surface_euler_from_genus":
            return {"key": "chi", "value": 2 - 2 * p.data["genus"]}
        if p.kind == "surface_genus_from_euler":
            return {"key": "genus", "value": (2 - p.data["chi"]) // 2}
        if p.kind == "torus_knot_crossing_number":
            p_val = p.data["p"]
            q_val = p.data["q"]
            return {"key": "crossing_number", "value": min((p_val - 1) * q_val, (q_val - 1) * p_val)}
        if p.kind == "connected_sum_definition":
            return {"key": "definition", "value": self.knowledge["connected_sum"]}
        if p.kind == "dehn_surgery_definition":
            return {"key": "definition", "value": self.knowledge["dehn_surgery"]}
        if p.kind == "hyperbolic_knot_definition":
            return {"key": "definition", "value": self.knowledge["hyperbolic_knot"]}
        if p.kind == "knot_vs_link_definition":
            return {"key": "knot", "value": self.knowledge["knot"]}
        raise ValueError(f"No expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> GeometricTopologyAnswer:
        return GeometricTopologyAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Surface formulas assume closed orientable surfaces unless otherwise stated.",
                "Torus knot crossing computation uses standard coprime p,q convention.",
            ],
            checks=["Primary outputs are independently recomputed during verify()."],
            confidence=confidence,
            next_steps=["Ask for knot invariants (Alexander/Jones), Heegaard splittings, or surgery examples."],
        )

    def _coerce(self, problem: dict[str, Any]) -> GeometricTopologyProblem:
        if isinstance(problem, GeometricTopologyProblem):
            return problem
        return GeometricTopologyProblem(problem["kind"], problem.get("raw_query", ""), problem.get("data", {}))

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return GeometricTopologyProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().replace("geometric-topology", "geometric topology").split())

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
    def _detect_topic(query: str) -> str:
        mapping = {
            "knot": "knot",
            "link": "link",
            "genus": "genus",
            "euler": "euler_characteristic",
            "torus knot": "torus_knot",
            "connected sum": "connected_sum",
            "dehn surgery": "dehn_surgery",
            "hyperbolic": "hyperbolic_knot",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "geometric_topology"

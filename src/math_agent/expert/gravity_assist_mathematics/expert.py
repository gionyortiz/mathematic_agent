"""Gravity Assist Mathematics Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GravityAssistMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GravityAssistMathematicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GravityAssistMathematicsExpert(ExpertModule):
    name = "gravity_assist_mathematics"
    description = "Expert for gravity-assist flyby geometry and core patched-conics flyby formulas."

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define gravity assist mathematics",
            "turn angle from eccentricity e 2",
            "eccentricity from periapsis radius 7000000 v_inf 4000 mu 3.986004418e14",
            "periapsis speed from v_inf 4000 rp 7000000 mu 3.986004418e14",
            "heliocentric speed bounds with planet speed 30000 and v_inf 6000",
            "leading vs trailing flyby effect",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "gravity assist",
            "flyby",
            "v_inf",
            "hyperbolic excess",
            "turn angle",
            "b-plane",
            "patched conics",
            "leading side",
            "trailing side",
            "slingshot",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Keep specific computational branches before broad definition routing.
        if self._mentions(q, "turn angle") and self._mentions(q, "eccentricity", "e"):
            e = self._extract_positive_number_after(q, ("eccentricity", "e"))
            return self._mk("turn_angle_from_e", raw, {"e": e})

        if self._mentions(q, "eccentricity") and self._mentions(q, "periapsis", "rp", "radius") and self._mentions(q, "v_inf", "hyperbolic excess"):
            rp = self._extract_positive_number_after(q, ("periapsis radius", "rp", "radius"))
            v_inf = self._extract_positive_number_after(q, ("v_inf", "hyperbolic excess speed"))
            mu = self._extract_positive_number_after(q, ("mu",))
            return self._mk("eccentricity_from_rp_vinf_mu", raw, {"rp": rp, "v_inf": v_inf, "mu": mu})

        if self._mentions(q, "periapsis speed"):
            rp = self._extract_positive_number_after(q, ("periapsis radius", "rp", "radius"))
            v_inf = self._extract_positive_number_after(q, ("v_inf", "hyperbolic excess speed"))
            mu = self._extract_positive_number_after(q, ("mu",))
            return self._mk("periapsis_speed", raw, {"rp": rp, "v_inf": v_inf, "mu": mu})

        if self._mentions(q, "heliocentric speed bounds", "speed bounds"):
            v_planet = self._extract_positive_number_after(q, ("planet speed", "v_planet", "vp"))
            v_inf = self._extract_positive_number_after(q, ("v_inf",))
            return self._mk("heliocentric_speed_bounds", raw, {"v_planet": v_planet, "v_inf": v_inf})

        if self._mentions(q, "leading", "trailing") and self._mentions(q, "flyby", "gravity assist"):
            return self._mk("leading_trailing_effect", raw, {})

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse gravity assist mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "turn_angle_from_e": self._solve_turn_angle_from_e,
            "eccentricity_from_rp_vinf_mu": self._solve_eccentricity_from_rp_vinf_mu,
            "periapsis_speed": self._solve_periapsis_speed,
            "heliocentric_speed_bounds": self._solve_heliocentric_speed_bounds,
            "leading_trailing_effect": self._solve_leading_trailing_effect,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown gravity-assist kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GravityAssistMathematicsAnswer):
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
        if not isinstance(answer, GravityAssistMathematicsAnswer):
            return f"Gravity-assist result: {answer}"

        lines = [
            "Gravity Assist Mathematics Expert Decision",
            "------------------------------------------",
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

    def _solve_definition(self, p: GravityAssistMathematicsProblem) -> tuple[GravityAssistMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["gravity_assist_mathematics"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_turn_angle_from_e(self, p: GravityAssistMathematicsProblem) -> tuple[GravityAssistMathematicsAnswer, list[Step]]:
        e = p.data["e"]
        if e <= 1.0:
            raise ValueError("Hyperbolic flyby requires eccentricity e > 1.")
        delta_rad = 2.0 * math.asin(1.0 / e)
        delta_deg = math.degrees(delta_rad)
        answer = self._answer(
            "turn_angle",
            "Computed flyby turn angle from hyperbola eccentricity.",
            {"delta_rad": delta_rad, "delta_deg": delta_deg},
            0.99,
        )
        return answer, [Step("Use delta = 2*asin(1/e)", f"delta = {delta_rad:.10f} rad")]

    def _solve_eccentricity_from_rp_vinf_mu(self, p: GravityAssistMathematicsProblem) -> tuple[GravityAssistMathematicsAnswer, list[Step]]:
        rp = p.data["rp"]
        v_inf = p.data["v_inf"]
        mu = p.data["mu"]
        e = 1.0 + (rp * v_inf * v_inf) / mu
        answer = self._answer(
            "hyperbola_eccentricity",
            "Computed flyby hyperbola eccentricity from periapsis and v_inf.",
            {"e": e},
            0.99,
        )
        return answer, [Step("Use e = 1 + r_p*v_inf^2/mu", f"e = {e:.10f}")]

    def _solve_periapsis_speed(self, p: GravityAssistMathematicsProblem) -> tuple[GravityAssistMathematicsAnswer, list[Step]]:
        rp = p.data["rp"]
        v_inf = p.data["v_inf"]
        mu = p.data["mu"]
        vp = math.sqrt(v_inf * v_inf + 2.0 * mu / rp)
        answer = self._answer(
            "periapsis_speed",
            "Computed planet-frame periapsis speed for hyperbolic flyby.",
            {"v_p": vp},
            0.99,
        )
        return answer, [Step("Use v_p = sqrt(v_inf^2 + 2mu/r_p)", f"v_p = {vp:.10f}")]

    def _solve_heliocentric_speed_bounds(self, p: GravityAssistMathematicsProblem) -> tuple[GravityAssistMathematicsAnswer, list[Step]]:
        v_planet = p.data["v_planet"]
        v_inf = p.data["v_inf"]
        v_out_max = v_planet + v_inf
        v_out_min = abs(v_planet - v_inf)
        answer = self._answer(
            "energy_exchange",
            "Computed idealized heliocentric outbound-speed bounds from vector alignment limits.",
            {"v_out_max": v_out_max, "v_out_min": v_out_min},
            0.97,
        )
        return answer, [Step("Use alignment bounds", f"v_out in [{v_out_min:.6f}, {v_out_max:.6f}]")]

    def _solve_leading_trailing_effect(self, p: GravityAssistMathematicsProblem) -> tuple[GravityAssistMathematicsAnswer, list[Step]]:
        answer = self._answer(
            "leading_vs_trailing",
            "Provided qualitative energy-change effect for leading/trailing flybys.",
            {
                "leading_side": "typically decreases heliocentric energy",
                "trailing_side": "typically increases heliocentric energy",
            },
            0.95,
        )
        return answer, [Step("Use standard prograde flyby heuristic", "leading: lose, trailing: gain")]

    def _expected_value(self, p: GravityAssistMathematicsProblem) -> dict[str, Any]:
        if p.kind == "turn_angle_from_e":
            e = p.data["e"]
            return {"key": "delta_rad", "value": 2.0 * math.asin(1.0 / e)}

        if p.kind == "eccentricity_from_rp_vinf_mu":
            rp = p.data["rp"]
            v_inf = p.data["v_inf"]
            mu = p.data["mu"]
            return {"key": "e", "value": 1.0 + (rp * v_inf * v_inf) / mu}

        if p.kind == "periapsis_speed":
            rp = p.data["rp"]
            v_inf = p.data["v_inf"]
            mu = p.data["mu"]
            return {"key": "v_p", "value": math.sqrt(v_inf * v_inf + 2.0 * mu / rp)}

        if p.kind == "heliocentric_speed_bounds":
            vp = p.data["v_planet"]
            v_inf = p.data["v_inf"]
            return {"key": "v_out_max", "value": vp + v_inf}

        if p.kind in {"definition", "leading_trailing_effect"}:
            key = "definition" if p.kind == "definition" else "leading_side"
            value = self.solve(self._problem_to_dict(p))[0].result[key]
            return {"key": key, "value": value}

        raise ValueError(f"No expected value mapping for {p.kind}")

    def _answer(
        self,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
        assumptions: list[str] | None = None,
        checks: list[str] | None = None,
        next_steps: list[str] | None = None,
    ) -> GravityAssistMathematicsAnswer:
        return GravityAssistMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=assumptions or ["Patched-conics, two-body flyby segment, no atmosphere."],
            checks=checks or ["Result follows standard hyperbolic flyby identities."],
            confidence=confidence,
            next_steps=next_steps or ["Provide full geometry (B-plane and approach angle) for mission-accurate design."],
        )

    def _detect_topic(self, q: str) -> str:
        topic_order = [
            "turn_angle",
            "hyperbola_eccentricity",
            "periapsis_speed",
            "hyperbolic_excess_speed",
            "b_plane",
            "leading_vs_trailing",
            "patched_conics",
            "gravity_assist_mathematics",
        ]
        for key in topic_order:
            if key.replace("_", " ") in q:
                return key
        return "gravity_assist_mathematics"

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = GravityAssistMathematicsProblem(kind=kind, raw_query=raw, data=data)
        return self._problem_to_dict(p)

    @staticmethod
    def _problem_to_dict(p: GravityAssistMathematicsProblem) -> dict[str, Any]:
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> GravityAssistMathematicsProblem:
        if isinstance(problem, GravityAssistMathematicsProblem):
            return problem
        return GravityAssistMathematicsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _extract_number_after(text: str, labels: tuple[str, ...], default: float | None = None) -> float:
        label_pat = "|".join(re.escape(lbl) for lbl in labels)
        pattern = rf"(?<!\\w)(?:{label_pat})(?!\\w)\s*(?:=|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
        m = re.search(pattern, text)
        if m:
            return float(m.group(1))

        numbers = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", text)
        if numbers:
            return float(numbers[-1])

        if default is not None:
            return float(default)

        raise ValueError(f"Could not extract number for labels {labels}.")

    @staticmethod
    def _extract_positive_number_after(text: str, labels: tuple[str, ...], default: float | None = None) -> float:
        value = GravityAssistMathematicsExpert._extract_number_after(text, labels, default)
        if value <= 0:
            raise ValueError(f"Expected positive number for labels {labels}, got {value}.")
        return value

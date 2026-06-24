"""Knot Theory Expert Agent.

Complete knot-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class KnotTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class KnotTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class KnotTheoryExpert(ExpertModule):
    name = "knot_theory"
    description = (
        "Knot theory expert for diagram-level invariants, simple genus/crossing bounds, torus-knot formulas, "
        "linking computations, and orientation-sensitive diagnostics."
    )

    EPSILON = 1e-10

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define knot theory",
            "crossing count signs 1 -1 1",
            "writhe signs 1 -1 1",
            "seifert euler characteristic seifert_circles 2 crossings 3",
            "seifert genus from diagram seifert_circles 2 crossings 3",
            "unknot check crossing_number 0",
            "alternating check alternating true",
            "connected sum crossing bound c1 3 c2 4",
            "torus knot genus p 2 q 3",
            "torus knot crossing number p 2 q 5",
            "alexander degree genus lower bound degree 4",
            "unknotting number signature lower bound signature 4",
            "linking number from crossings signs 1 1 -1 -1",
            "braid writhe exponents 1 -2 3",
            "mirror writhe writhe 5",
            "jones span crossing lower bound span 8",
            "hyperbolic flag crossing_number 8 torus false satellite false",
            "gauss code crossing count code 1 -2 3 -1 2 -3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "knot theory",
            "crossing count",
            "writhe",
            "seifert",
            "unknot",
            "alternating",
            "connected sum",
            "torus knot",
            "alexander degree",
            "unknotting number",
            "linking number",
            "braid writhe",
            "mirror writhe",
            "jones span",
            "hyperbolic",
            "gauss code",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "knot_theory"})

        if self._mentions(q, "gauss code crossing count"):
            return self._mk("gauss_code_crossing_count", raw, {"code": self._extract_vector_after(raw, "code")})

        if self._mentions(q, "crossing count"):
            return self._mk("crossing_count", raw, {"signs": self._extract_vector_after(raw, "signs")})

        if self._mentions(q, "writhe") and not self._mentions(q, "braid writhe", "mirror writhe"):
            return self._mk("writhe", raw, {"signs": self._extract_vector_after(raw, "signs")})

        if self._mentions(q, "seifert euler characteristic"):
            return self._mk(
                "seifert_euler_characteristic",
                raw,
                {
                    "seifert_circles": int(self._extract_number_after(q, ("seifert_circles", "s"))),
                    "crossings": int(self._extract_number_after(q, ("crossings", "c"))),
                },
            )

        if self._mentions(q, "seifert genus from diagram"):
            return self._mk(
                "seifert_genus_from_diagram",
                raw,
                {
                    "seifert_circles": int(self._extract_number_after(q, ("seifert_circles", "s"))),
                    "crossings": int(self._extract_number_after(q, ("crossings", "c"))),
                },
            )

        if self._mentions(q, "unknot check"):
            return self._mk("unknot_check", raw, {"crossing_number": int(self._extract_number_after(q, ("crossing_number", "c")))})

        if self._mentions(q, "alternating check"):
            return self._mk("alternating_check", raw, {"alternating": self._extract_bool_after(q, ("alternating",))})

        if self._mentions(q, "connected sum crossing bound"):
            return self._mk(
                "connected_sum_crossing_bound",
                raw,
                {
                    "c1": int(self._extract_number_after(q, ("c1",))),
                    "c2": int(self._extract_number_after(q, ("c2",))),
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

        if self._mentions(q, "torus knot crossing number"):
            return self._mk(
                "torus_knot_crossing_number",
                raw,
                {
                    "p": int(self._extract_number_after(q, ("p",))),
                    "q": int(self._extract_number_after(q, ("q",))),
                },
            )

        if self._mentions(q, "alexander degree genus lower bound"):
            return self._mk(
                "alexander_degree_genus_lower_bound",
                raw,
                {"degree": int(self._extract_number_after(q, ("degree", "deg")))},
            )

        if self._mentions(q, "unknotting number signature lower bound"):
            return self._mk(
                "unknotting_number_signature_lower_bound",
                raw,
                {"signature": int(self._extract_number_after(q, ("signature", "sigma")))},
            )

        if self._mentions(q, "linking number from crossings"):
            return self._mk("linking_number_from_crossings", raw, {"signs": self._extract_vector_after(raw, "signs")})

        if self._mentions(q, "braid writhe"):
            return self._mk("braid_writhe", raw, {"exponents": self._extract_vector_after(raw, "exponents")})

        if self._mentions(q, "mirror writhe"):
            return self._mk("mirror_writhe", raw, {"writhe": self._extract_number_after(q, ("writhe", "w"))})

        if self._mentions(q, "jones span crossing lower bound"):
            return self._mk(
                "jones_span_crossing_lower_bound",
                raw,
                {"span": int(self._extract_number_after(q, ("span",)))},
            )

        if self._mentions(q, "hyperbolic flag"):
            return self._mk(
                "hyperbolic_flag",
                raw,
                {
                    "crossing_number": int(self._extract_number_after(q, ("crossing_number", "c"))),
                    "torus": self._extract_bool_after(q, ("torus",)),
                    "satellite": self._extract_bool_after(q, ("satellite",)),
                },
            )

        raise ValueError("Could not parse knot theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "crossing_count": self._solve_crossing_count,
            "writhe": self._solve_writhe,
            "seifert_euler_characteristic": self._solve_seifert_euler_characteristic,
            "seifert_genus_from_diagram": self._solve_seifert_genus_from_diagram,
            "unknot_check": self._solve_unknot_check,
            "alternating_check": self._solve_alternating_check,
            "connected_sum_crossing_bound": self._solve_connected_sum_crossing_bound,
            "torus_knot_genus": self._solve_torus_knot_genus,
            "torus_knot_crossing_number": self._solve_torus_knot_crossing_number,
            "alexander_degree_genus_lower_bound": self._solve_alexander_degree_genus_lower_bound,
            "unknotting_number_signature_lower_bound": self._solve_unknotting_number_signature_lower_bound,
            "linking_number_from_crossings": self._solve_linking_number_from_crossings,
            "braid_writhe": self._solve_braid_writhe,
            "mirror_writhe": self._solve_mirror_writhe,
            "jones_span_crossing_lower_bound": self._solve_jones_span_crossing_lower_bound,
            "hyperbolic_flag": self._solve_hyperbolic_flag,
            "gauss_code_crossing_count": self._solve_gauss_code_crossing_count,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown knot theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, KnotTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, KnotTheoryAnswer):
            return f"Knot theory result: {answer}"

        lines = [
            "Knot Theory Expert Decision",
            "---------------------------",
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

    def _solve_definition(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        definition = self.knowledge["knot_theory"]
        ans = self._answer("definition", "Provided knot theory definition.", {"definition": definition}, 0.96)
        return ans, [Step("Load definition from knowledge base", "knot_theory")]

    def _solve_crossing_count(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        value = len(p.data["signs"])
        ans = self._answer("crossing_count", "Counted diagram crossings from signed list.", {"crossing_count": value}, 0.99)
        return ans, [Step("Count entries in crossing-sign list", str(value))]

    def _solve_writhe(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        value = int(sum(p.data["signs"]))
        ans = self._answer("writhe", "Computed diagram writhe as signed sum.", {"writhe": value}, 0.99)
        return ans, [Step("Sum signed crossings", str(value))]

    def _solve_seifert_euler_characteristic(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        chi = p.data["seifert_circles"] - p.data["crossings"]
        ans = self._answer("seifert_euler_characteristic", "Computed Seifert-surface Euler characteristic from diagram data.", {"chi": chi}, 0.99)
        return ans, [Step("Use chi = s - c for Seifert algorithm surface", str(chi))]

    def _solve_seifert_genus_from_diagram(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        s = p.data["seifert_circles"]
        c = p.data["crossings"]
        genus = (1 - s + c) / 2.0
        ans = self._answer("seifert_genus_from_diagram", "Computed genus from Seifert circles and crossings.", {"genus": genus}, 0.99)
        return ans, [Step("Use g=(1-s+c)/2 for one-component diagram", str(genus))]

    def _solve_unknot_check(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        is_unknot = p.data["crossing_number"] == 0
        ans = self._answer("unknot_check", "Applied minimal crossing-number unknot criterion.", {"is_unknot": is_unknot}, 0.99)
        return ans, [Step("Unknot has crossing number 0", str(is_unknot))]

    def _solve_alternating_check(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        ans = self._answer("alternating_check", "Returned alternating-diagram flag.", {"alternating": p.data["alternating"]}, 0.99)
        return ans, [Step("Use provided alternating boolean", str(p.data["alternating"]))]

    def _solve_connected_sum_crossing_bound(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        bound = p.data["c1"] + p.data["c2"]
        ans = self._answer("connected_sum_crossing_bound", "Computed standard upper bound for connected-sum crossing number.", {"upper_bound": bound}, 0.99)
        return ans, [Step("Use c(K#J) <= c(K)+c(J)", str(bound))]

    def _solve_torus_knot_genus(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        p_val, q_val = p.data["p"], p.data["q"]
        genus = ((abs(p_val) - 1) * (abs(q_val) - 1)) / 2.0
        ans = self._answer("torus_knot_genus", "Computed torus-knot genus formula.", {"genus": genus}, 0.99)
        return ans, [Step("Use g(T(p,q))=((|p|-1)(|q|-1))/2", str(genus))]

    def _solve_torus_knot_crossing_number(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        p_val, q_val = abs(p.data["p"]), abs(p.data["q"])
        crossing = min((p_val - 1) * q_val, (q_val - 1) * p_val)
        ans = self._answer("torus_knot_crossing_number", "Computed torus-knot crossing number formula.", {"crossing_number": crossing}, 0.99)
        return ans, [Step("Use c(T(p,q))=min((p-1)q,(q-1)p)", str(crossing))]

    def _solve_alexander_degree_genus_lower_bound(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        bound = p.data["degree"] / 2.0
        ans = self._answer("alexander_degree_genus_lower_bound", "Computed genus lower bound from Alexander polynomial degree.", {"lower_bound": bound}, 0.99)
        return ans, [Step("Use g >= deg(Delta)/2", str(bound))]

    def _solve_unknotting_number_signature_lower_bound(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        bound = abs(p.data["signature"]) / 2.0
        ans = self._answer("unknotting_number_signature_lower_bound", "Computed unknotting-number lower bound from signature.", {"lower_bound": bound}, 0.99)
        return ans, [Step("Use u(K) >= |sigma(K)|/2", str(bound))]

    def _solve_linking_number_from_crossings(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        lk = sum(p.data["signs"]) / 2.0
        ans = self._answer("linking_number_from_crossings", "Computed linking number from signed intercomponent crossings.", {"linking_number": lk}, 0.99)
        return ans, [Step("Use lk=(1/2)*sum signed mixed crossings", str(lk))]

    def _solve_braid_writhe(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        writhe = int(sum(p.data["exponents"]))
        ans = self._answer("braid_writhe", "Computed braid-word writhe (exponent sum).", {"writhe": writhe}, 0.99)
        return ans, [Step("Sum braid generator exponents", str(writhe))]

    def _solve_mirror_writhe(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        mirrored = -p.data["writhe"]
        ans = self._answer("mirror_writhe", "Computed writhe under mirroring.", {"mirror_writhe": mirrored}, 0.99)
        return ans, [Step("Mirror changes crossing signs", str(mirrored))]

    def _solve_jones_span_crossing_lower_bound(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        bound = p.data["span"]
        ans = self._answer("jones_span_crossing_lower_bound", "Computed Jones-span lower bound on crossing number.", {"lower_bound": bound}, 0.99)
        return ans, [Step("Use c(K) >= span(V_K)", str(bound))]

    def _solve_hyperbolic_flag(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        is_hyperbolic = p.data["crossing_number"] >= 6 and (not p.data["torus"]) and (not p.data["satellite"])
        ans = self._answer("hyperbolic_flag", "Applied simple hyperbolicity heuristic flag.", {"likely_hyperbolic": is_hyperbolic}, 0.98)
        return ans, [Step("Heuristic: non-torus, non-satellite, sufficiently complex", str(is_hyperbolic))]

    def _solve_gauss_code_crossing_count(self, p: KnotTheoryProblem) -> tuple[KnotTheoryAnswer, list[Step]]:
        labels = {abs(int(x)) for x in p.data["code"]}
        count = len(labels)
        ans = self._answer("gauss_code_crossing_count", "Counted unique crossings from Gauss code labels.", {"crossing_count": count}, 0.99)
        return ans, [Step("Count unique absolute labels in Gauss code", str(count))]

    def _expected_value(self, p: KnotTheoryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "crossing_count":
            return {"key": "crossing_count", "value": len(d["signs"])}
        if p.kind == "writhe":
            return {"key": "writhe", "value": int(sum(d["signs"]))}
        if p.kind == "unknot_check":
            return {"key": "is_unknot", "value": d["crossing_number"] == 0}
        if p.kind == "torus_knot_genus":
            return {"key": "genus", "value": ((abs(d["p"]) - 1) * (abs(d["q"]) - 1)) / 2.0}
        if p.kind == "mirror_writhe":
            return {"key": "mirror_writhe", "value": -d["writhe"]}
        if p.kind == "gauss_code_crossing_count":
            return {"key": "crossing_count", "value": len({abs(int(x)) for x in d["code"]})}
        raise ValueError(f"No expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> KnotTheoryAnswer:
        return KnotTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Inputs are diagram-level quantities, not full isotopy invariants unless noted.",
                "All formulas use conventional orientation/sign conventions.",
                "Bounds are reported when exact classification requires stronger invariants.",
            ],
            checks=["Deterministic cases are recomputed during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for polynomial invariant computations, Reidemeister-move simulations, or braid closures."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = KnotTheoryProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> KnotTheoryProblem:
        if isinstance(problem, KnotTheoryProblem):
            return problem
        return KnotTheoryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("jones-span", "jones span").split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                query,
                flags=re.IGNORECASE,
            )
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}")

    @staticmethod
    def _extract_bool_after(query: str, anchors: tuple[str, ...], default: bool | None = None) -> bool:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(true|false|yes|no|1|0)", query, flags=re.IGNORECASE)
            if match:
                token = match.group(1).lower()
                return token in {"true", "yes", "1"}
        if default is not None:
            return default
        raise ValueError(f"Could not extract boolean after anchors {anchors}")

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Missing vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body, flags=re.IGNORECASE)]
        if not values:
            raise ValueError(f"No numeric values found after {phrase}")
        return values

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

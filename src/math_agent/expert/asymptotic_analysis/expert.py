"""Asymptotic Analysis Expert Agent.

Complete asymptotic-analysis reasoning subsystem.

Handles:
- Big-O notation
- Big-Omega notation
- Big-Theta notation
- little-o notation
- asymptotic equivalence
- dominant term extraction
- polynomial growth comparison
- logarithmic / polynomial / exponential comparison
- limit ratio tests
- algorithm complexity classification
- recurrence Master Theorem basics
- Stirling approximation
- harmonic-number approximation
- growth hierarchy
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
class AsymptoticAnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AsymptoticAnalysisAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AsymptoticAnalysisExpert(ExpertModule):
    name = "asymptotic_analysis"
    description = (
        "Asymptotic analysis expert for Big-O, Big-Theta, Big-Omega, little-o, "
        "dominant terms, growth comparison, limit ratios, recurrence estimates, "
        "Stirling approximation, and algorithm complexity classification."
    )

    ASYM_N = sp.Symbol("n", positive=True)

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define asymptotic analysis",
            "define big o",
            "dominant term 3*n^3 + 2*n^2 + 7",
            "big o of 3*n^3 + 2*n^2 + 7",
            "compare growth n^2 and n log n",
            "compare growth 2^n and n^10",
            "limit ratio n^2 over n^3",
            "asymptotic equivalent n^2 + 3*n over n^2",
            "little o check n over n^2",
            "theta check 5*n^2 + 7*n against n^2",
            "complexity classify n log n",
            "master theorem a 2 b 2 d 1",
            "master theorem a 2 b 2 d 2",
            "stirling n 10",
            "harmonic approximation n 1000",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "asymptotic",
            "big o",
            "big-o",
            "big omega",
            "big-omega",
            "big theta",
            "big-theta",
            "little o",
            "little-o",
            "dominant term",
            "growth rate",
            "compare growth",
            "limit ratio",
            "asymptotic equivalent",
            "complexity",
            "time complexity",
            "space complexity",
            "master theorem",
            "stirling",
            "harmonic approximation",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return AsymptoticAnalysisProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "dominant term"):
            expr = self._extract_expression_after(raw, ("dominant term",))
            return AsymptoticAnalysisProblem(
                kind="dominant_term",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "big o of", "big-o of"):
            expr = self._extract_expression_after(raw, ("big o of", "big-o of"))
            return AsymptoticAnalysisProblem(
                kind="big_o_polynomial",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "compare growth"):
            f_text, g_text = self._extract_two_expressions(raw, "compare growth", "and")
            return AsymptoticAnalysisProblem(
                kind="growth_comparison",
                raw_query=raw,
                data={"f": f_text, "g": g_text},
            ).__dict__

        if self._mentions(q, "limit ratio"):
            f_text, g_text = self._extract_two_expressions(raw, "limit ratio", "over")
            return AsymptoticAnalysisProblem(
                kind="limit_ratio",
                raw_query=raw,
                data={"f": f_text, "g": g_text},
            ).__dict__

        if self._mentions(q, "asymptotic equivalent"):
            f_text, g_text = self._extract_two_expressions(raw, "asymptotic equivalent", "over")
            return AsymptoticAnalysisProblem(
                kind="asymptotic_equivalence",
                raw_query=raw,
                data={"f": f_text, "g": g_text},
            ).__dict__

        if self._mentions(q, "little o check", "little-o check"):
            f_text, g_text = self._extract_two_expressions(raw, "little o check", "over")
            return AsymptoticAnalysisProblem(
                kind="little_o_check",
                raw_query=raw,
                data={"f": f_text, "g": g_text},
            ).__dict__

        if self._mentions(q, "theta check", "big theta check"):
            f_text, g_text = self._extract_two_expressions(raw, "theta check", "against")
            return AsymptoticAnalysisProblem(
                kind="theta_check",
                raw_query=raw,
                data={"f": f_text, "g": g_text},
            ).__dict__

        if self._mentions(q, "complexity classify", "time complexity", "space complexity"):
            expr = self._extract_expression_after(
                raw, ("complexity classify", "time complexity", "space complexity")
            )
            return AsymptoticAnalysisProblem(
                kind="complexity_classification",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "master theorem"):
            return AsymptoticAnalysisProblem(
                kind="master_theorem",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "d": self._extract_number_after(q, ("d",)),
                },
            ).__dict__

        if self._mentions(q, "stirling"):
            return AsymptoticAnalysisProblem(
                kind="stirling_approximation",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "harmonic approximation"):
            return AsymptoticAnalysisProblem(
                kind="harmonic_approximation",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        raise ValueError("Could not parse asymptotic analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "dominant_term": self._solve_dominant_term,
            "big_o_polynomial": self._solve_big_o_polynomial,
            "growth_comparison": self._solve_growth_comparison,
            "limit_ratio": self._solve_limit_ratio,
            "asymptotic_equivalence": self._solve_asymptotic_equivalence,
            "little_o_check": self._solve_little_o_check,
            "theta_check": self._solve_theta_check,
            "complexity_classification": self._solve_complexity_classification,
            "master_theorem": self._solve_master_theorem,
            "stirling_approximation": self._solve_stirling,
            "harmonic_approximation": self._solve_harmonic,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown asymptotic analysis kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AsymptoticAnalysisAnswer):
            return False, 0.0

        try:
            r = answer.result

            if p.kind == "limit_ratio":
                expected = self._limit_ratio(p.data["f"], p.data["g"])
                ok = str(r["limit_ratio"]) == str(expected)

            elif p.kind == "asymptotic_equivalence":
                expected = self._limit_ratio(p.data["f"], p.data["g"])
                ok = r["asymptotically_equivalent"] == (expected == 1)

            elif p.kind == "little_o_check":
                expected = self._limit_ratio(p.data["f"], p.data["g"])
                ok = r["is_little_o"] == (expected == 0)

            elif p.kind == "theta_check":
                expected = self._limit_ratio(p.data["f"], p.data["g"])
                ok = r["is_theta"] == self._is_positive_finite(expected)

            elif p.kind == "stirling_approximation":
                n = p.data["n"]
                expected = math.sqrt(2 * math.pi * n) * (n / math.e) ** n
                ok = self._close(r["stirling_approximation"], expected)

            elif p.kind == "harmonic_approximation":
                n = p.data["n"]
                gamma = 0.5772156649015329
                expected = math.log(n) + gamma + 1 / (2 * n)
                ok = self._close(r["harmonic_approximation"], expected)

            else:
                ok = bool(r)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AsymptoticAnalysisAnswer):
            return f"Asymptotic analysis result: {answer}"

        lines = [
            "Asymptotic Analysis Expert Decision",
            "-----------------------------------",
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

    def _solve_definition(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("asymptotic_analysis"))

        answer = AsymptoticAnalysisAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual asymptotic-analysis query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for Big-O, dominant term, limit ratio, or Master Theorem analysis."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_dominant_term(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        dominant = self._dominant_term(expr)

        answer = AsymptoticAnalysisAnswer(
            topic="dominant_term",
            conclusion="Extracted the dominant growth term as n approaches infinity.",
            result={"expression": str(expr), "dominant_term": str(dominant)},
            assumptions=["Variable is n.", "Asymptotic direction is n -> infinity."],
            checks=["Dominant term selected by highest asymptotic growth order."],
            confidence=0.93,
            next_steps=["Ask for Big-O or Theta classification."],
        )
        return answer, [Step("Find dominant term", str(dominant))]

    def _solve_big_o_polynomial(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        expr = self._to_expr(p.data["expr"])
        dominant = self._dominant_term(expr)
        big_o = f"O({dominant})"

        answer = AsymptoticAnalysisAnswer(
            topic="big_o",
            conclusion="Classified expression using dominant-term Big-O.",
            result={"expression": str(expr), "dominant_term": str(dominant), "big_o": big_o},
            assumptions=["Variable is n.", "Constants and lower-order terms are dropped."],
            checks=["Big-O uses an upper growth bound."],
            confidence=0.94,
            next_steps=["Ask for Big-Theta or limit-ratio verification."],
        )
        return answer, [Step("Drop constants and lower-order terms", big_o)]

    def _solve_growth_comparison(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        ratio = self._limit_ratio(p.data["f"], p.data["g"])
        relation = self._growth_relation_from_ratio(ratio)

        answer = AsymptoticAnalysisAnswer(
            topic="growth_comparison",
            conclusion="Compared growth using limit of f(n)/g(n).",
            result={"f": p.data["f"], "g": p.data["g"], "limit_ratio": str(ratio), "relation": relation},
            assumptions=["Variable is n.", "Comparison is as n -> infinity."],
            checks=["Limit ratio determines relative growth when it exists."],
            confidence=0.95,
            next_steps=["Ask for proof using Big-O, little-o, or Theta notation."],
        )
        return answer, [Step("Compute limit ratio", f"limit={ratio}, relation={relation}")]

    def _solve_limit_ratio(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        ratio = self._limit_ratio(p.data["f"], p.data["g"])

        answer = AsymptoticAnalysisAnswer(
            topic="limit_ratio",
            conclusion="Computed asymptotic limit ratio f(n)/g(n).",
            result={"f": p.data["f"], "g": p.data["g"], "limit_ratio": str(ratio)},
            assumptions=["Variable is n.", "Limit is n -> infinity."],
            checks=["Symbolic limit computed."],
            confidence=0.96,
            next_steps=["Ask whether this proves little-o or Theta."],
        )
        return answer, [Step("Compute lim f/g", str(ratio))]

    def _solve_asymptotic_equivalence(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        ratio = self._limit_ratio(p.data["f"], p.data["g"])
        equivalent = ratio == 1

        answer = AsymptoticAnalysisAnswer(
            topic="asymptotic_equivalence",
            conclusion="Checked whether f(n) ~ g(n).",
            result={"limit_ratio": str(ratio), "asymptotically_equivalent": bool(equivalent)},
            assumptions=["f ~ g means lim f/g = 1."],
            checks=["Computed limit ratio."],
            confidence=0.96,
            next_steps=["Ask for dominant term or error term."],
        )
        return answer, [Step("Check lim f/g = 1", str(equivalent))]

    def _solve_little_o_check(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        ratio = self._limit_ratio(p.data["f"], p.data["g"])
        is_little_o = ratio == 0

        answer = AsymptoticAnalysisAnswer(
            topic="little_o",
            conclusion="Checked whether f(n) = o(g(n)).",
            result={"limit_ratio": str(ratio), "is_little_o": bool(is_little_o)},
            assumptions=["f=o(g) means lim f/g = 0."],
            checks=["Computed symbolic limit ratio."],
            confidence=0.96,
            next_steps=["Ask for Big-O or Theta comparison."],
        )
        return answer, [Step("Check lim f/g = 0", str(is_little_o))]

    def _solve_theta_check(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        ratio = self._limit_ratio(p.data["f"], p.data["g"])
        is_theta = self._is_positive_finite(ratio)

        answer = AsymptoticAnalysisAnswer(
            topic="big_theta",
            conclusion="Checked whether f(n)=Theta(g(n)).",
            result={"limit_ratio": str(ratio), "is_theta": bool(is_theta)},
            assumptions=["A positive finite limit ratio implies Theta-equivalence."],
            checks=["Computed symbolic limit ratio."],
            confidence=0.95,
            next_steps=["Ask for Big-O and Big-Omega separately."],
        )
        return answer, [Step("Check positive finite ratio", str(is_theta))]

    def _solve_complexity_classification(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        expr = p.data["expr"]
        classification = self._classify_complexity(expr)

        answer = AsymptoticAnalysisAnswer(
            topic="algorithm_complexity",
            conclusion="Classified algorithmic growth family.",
            result={"expression": expr, "classification": classification},
            assumptions=["Input is an informal complexity expression in n."],
            checks=["Matched against standard growth hierarchy."],
            confidence=0.90,
            next_steps=["Ask for comparison against another complexity."],
        )
        return answer, [Step("Match growth family", classification)]

    def _solve_master_theorem(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        d = p.data["d"]

        if a <= 0 or b <= 1:
            raise ValueError("Master theorem requires a > 0 and b > 1.")

        critical = math.log(a, b)

        if d < critical:
            case = "case 1"
            complexity = f"Theta(n^{critical})"
        elif self._close(d, critical):
            case = "case 2"
            complexity = f"Theta(n^{d} log n)"
        else:
            case = "case 3"
            complexity = f"Theta(n^{d})"

        answer = AsymptoticAnalysisAnswer(
            topic="master_theorem",
            conclusion="Applied Master Theorem to T(n)=aT(n/b)+Theta(n^d).",
            result={
                "a": a,
                "b": b,
                "d": d,
                "critical_exponent_log_b_a": critical,
                "case": case,
                "complexity": complexity,
            },
            assumptions=["Regularity condition assumed for case 3.", "f(n)=Theta(n^d)."],
            checks=["Compared d with log_b(a)."],
            confidence=0.93,
            next_steps=["Ask for recurrence expansion tree explanation."],
        )
        return answer, [Step("Compare d with log_b(a)", f"d={d}, log_b(a)={critical}, {case}")]

    def _solve_stirling(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        n = int(p.data["n"])
        if n <= 0:
            raise ValueError("Stirling approximation requires n > 0.")

        approx = math.sqrt(2 * math.pi * n) * (n / math.e) ** n
        exact = math.factorial(n)
        relative_error = abs(approx - exact) / exact

        answer = AsymptoticAnalysisAnswer(
            topic="stirling_approximation",
            conclusion="Computed Stirling approximation for n!.",
            result={
                "n": n,
                "stirling_approximation": approx,
                "exact_factorial": exact,
                "relative_error": relative_error,
            },
            assumptions=["Using first-order Stirling formula sqrt(2pi n)(n/e)^n."],
            checks=["Compared approximation against exact factorial for this n."],
            confidence=0.94,
            next_steps=["Ask for log-factorial approximation for large n."],
        )
        return answer, [Step("Apply Stirling formula", str(approx))]

    def _solve_harmonic(
        self, p: AsymptoticAnalysisProblem
    ) -> tuple[AsymptoticAnalysisAnswer, list[Step]]:
        n = int(p.data["n"])
        if n <= 0:
            raise ValueError("Harmonic approximation requires n > 0.")

        gamma = 0.5772156649015329
        approx = math.log(n) + gamma + 1 / (2 * n)

        answer = AsymptoticAnalysisAnswer(
            topic="harmonic_approximation",
            conclusion="Approximated harmonic number H_n.",
            result={"n": n, "harmonic_approximation": approx},
            assumptions=["Uses H_n ~= log(n)+gamma+1/(2n)."],
            checks=["Standard asymptotic expansion first correction included."],
            confidence=0.92,
            next_steps=["Ask for exact harmonic number or error bound."],
        )
        return answer, [Step("Apply harmonic approximation", str(approx))]

    def _coerce(self, problem: dict[str, Any]) -> AsymptoticAnalysisProblem:
        if isinstance(problem, AsymptoticAnalysisProblem):
            return problem
        return AsymptoticAnalysisProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        normalized = expression.replace("^", "**").replace("log n", "log(n)")
        return parse_expr(
            normalized,
            transformations=standard_transformations
            + (implicit_multiplication_application, convert_xor),
            local_dict={"n": self.ASYM_N},
            evaluate=True,
        )

    def _limit_ratio(self, f_text: str, g_text: str) -> Any:
        n = self.ASYM_N
        f_expr = self._to_expr(f_text)
        g_expr = self._to_expr(g_text)
        return sp.limit(f_expr / g_expr, n, sp.oo)

    def _dominant_term(self, expr: sp.Expr) -> Any:
        n = self.ASYM_N
        expanded = sp.expand(expr)

        if expanded.is_Add:
            terms = expanded.as_ordered_terms()
        else:
            terms = [expanded]

        best = terms[0]
        for term in terms[1:]:
            ratio = sp.limit(abs(term / best), n, sp.oo)
            if ratio in (sp.oo, -sp.oo):
                best = term

        return sp.simplify(best)

    @staticmethod
    def _growth_relation_from_ratio(ratio: Any) -> str:
        if ratio == 0:
            return "f grows strictly slower than g; f=o(g)."
        if ratio == 1:
            return "f and g are asymptotically equivalent; f~g."
        if ratio in (sp.oo, -sp.oo):
            return "f grows faster than g."
        if ratio.is_number:
            return "f and g have the same order; f=Theta(g)."
        return "growth comparison is inconclusive from symbolic limit."

    @staticmethod
    def _is_positive_finite(value: Any) -> bool:
        if value in (sp.oo, -sp.oo, sp.zoo):
            return False
        try:
            return bool(value > 0)
        except Exception:
            return False

    @staticmethod
    def _classify_complexity(expr: str) -> str:
        q = " ".join(expr.lower().replace("^", "**").split())

        if "1" == q or q == "constant":
            return "constant time: O(1)"
        if "log" in q and "n" in q and "n" not in q.replace("log n", ""):
            return "logarithmic time: O(log n)"
        if "n log n" in q or "n*log" in q or "n log" in q:
            return "linearithmic time: O(n log n)"
        if "2^n" in q or "2**n" in q or "exponential" in q:
            return "exponential time"
        if "n!" in q or "factorial" in q:
            return "factorial time"
        if "n^3" in q or "n**3" in q:
            return "cubic time: O(n^3)"
        if "n^2" in q or "n**2" in q:
            return "quadratic time: O(n^2)"
        if "n" in q:
            return "linear time: O(n)"

        return "unknown or custom complexity family"

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("big-o", "big o")
            .replace("big-theta", "big theta")
            .replace("big-omega", "big omega")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @staticmethod
    def _extract_number_after(
        query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(phrase, "", result, flags=re.IGNORECASE)
        return result.strip(" :")

    @staticmethod
    def _extract_two_expressions(raw: str, prefix: str, separator: str) -> tuple[str, str]:
        body = re.sub(prefix, "", raw, flags=re.IGNORECASE).strip(" :")
        pieces = re.split(
            rf"\s+{re.escape(separator)}\s+", body, maxsplit=1, flags=re.IGNORECASE
        )
        if len(pieces) != 2:
            raise ValueError(f"Expected two expressions separated by '{separator}'.")
        return pieces[0].strip(), pieces[1].strip()

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "asymptotic analysis": "asymptotic_analysis",
            "big o": "big_o",
            "big omega": "big_omega",
            "big theta": "big_theta",
            "little o": "little_o",
            "dominant term": "dominant_term",
            "growth rate": "growth_rate",
            "master theorem": "master_theorem",
            "stirling": "stirling_approximation",
            "harmonic": "harmonic_asymptotic",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "asymptotic_analysis"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

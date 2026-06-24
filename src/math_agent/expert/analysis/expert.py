"""Analysis Expert Agent.

Complete mathematical-analysis reasoning subsystem.

Handles:
- limits
- continuity
- derivatives as local rate of change
- sequence convergence
- series convergence basics
- p-series test
- geometric series test
- ratio test
- absolute convergence
- interval checks
- supremum / infimum basics
- epsilon-delta concept explanations
- real analysis definitions
- complex analysis definitions
"""

from __future__ import annotations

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
class AnalysisProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AnalysisAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AnalysisExpert(ExpertModule):
    name = "analysis"
    description = (
        "Mathematical analysis expert for limits, continuity, convergence, "
        "sequences, series, derivatives, real analysis, complex analysis, "
        "supremum, infimum, and epsilon-delta reasoning."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define real analysis",
            "define epsilon delta",
            "limit sin(x)/x as x to 0",
            "limit 1/x as x to infinity",
            "check continuity x^2 at x 2",
            "sequence convergence formula 1/n",
            "sequence convergence formula n/(n+1)",
            "geometric series ratio 0.5",
            "p series p 2",
            "p series p 0.5",
            "ratio test expression factorial over n^n",
            "supremum of 1 2 3 4",
            "infimum of 1 2 3 4",
            "absolute convergence terms (-1)^n/n^2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "analysis",
            "real analysis",
            "complex analysis",
            "functional analysis",
            "limit",
            "continuity",
            "continuous",
            "convergence",
            "converges",
            "diverges",
            "sequence",
            "series",
            "p series",
            "geometric series",
            "ratio test",
            "absolute convergence",
            "epsilon delta",
            "epsilon-delta",
            "supremum",
            "infimum",
            "bounded",
            "open interval",
            "closed interval",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return AnalysisProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "limit"):
            expr = self._extract_between(raw, "limit", "as").strip()
            variable, target = self._parse_limit_target(q)
            return AnalysisProblem(
                kind="limit",
                raw_query=raw,
                data={"expr": expr, "variable": variable, "target": target},
            ).__dict__

        if self._mentions(q, "continuity", "continuous"):
            expr = self._extract_expression_after(raw, ("check continuity", "continuity", "continuous"))
            point = self._extract_number_after(q, ("at x", "x", "at"), default=0.0)
            return AnalysisProblem(
                kind="continuity_at_point",
                raw_query=raw,
                data={"expr": expr, "variable": "x", "point": point},
            ).__dict__

        if self._mentions(q, "sequence convergence", "sequence"):
            expr = self._extract_expression_after(raw, ("sequence convergence formula", "sequence formula", "sequence"))
            return AnalysisProblem(
                kind="sequence_limit",
                raw_query=raw,
                data={"expr": expr, "variable": "n"},
            ).__dict__

        if self._mentions(q, "geometric series"):
            ratio = self._extract_number_after(q, ("ratio", "r"), default=self._last_number(q))
            return AnalysisProblem(
                kind="geometric_series_test",
                raw_query=raw,
                data={"ratio": ratio},
            ).__dict__

        if self._mentions(q, "p series", "p-series"):
            p_value = self._extract_number_after(q, ("p",), default=self._last_number(q))
            return AnalysisProblem(
                kind="p_series_test",
                raw_query=raw,
                data={"p": p_value},
            ).__dict__

        if self._mentions(q, "ratio test"):
            return AnalysisProblem(
                kind="ratio_test_concept",
                raw_query=raw,
                data={"expr": raw},
            ).__dict__

        if self._mentions(q, "absolute convergence"):
            return AnalysisProblem(
                kind="absolute_convergence_concept",
                raw_query=raw,
                data={"expr": raw},
            ).__dict__

        if self._mentions(q, "supremum"):
            values = self._extract_numbers(q)
            return AnalysisProblem(
                kind="supremum_finite_set",
                raw_query=raw,
                data={"values": values},
            ).__dict__

        if self._mentions(q, "infimum"):
            values = self._extract_numbers(q)
            return AnalysisProblem(
                kind="infimum_finite_set",
                raw_query=raw,
                data={"values": values},
            ).__dict__

        raise ValueError("Could not parse analysis query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "limit": self._solve_limit,
            "continuity_at_point": self._solve_continuity_at_point,
            "sequence_limit": self._solve_sequence_limit,
            "geometric_series_test": self._solve_geometric_series_test,
            "p_series_test": self._solve_p_series_test,
            "ratio_test_concept": self._solve_ratio_test_concept,
            "absolute_convergence_concept": self._solve_absolute_convergence_concept,
            "supremum_finite_set": self._solve_supremum,
            "infimum_finite_set": self._solve_infimum,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown analysis kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AnalysisAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "limit":
                x = sp.Symbol(p.data["variable"])
                expected = sp.limit(self._to_expr(p.data["expr"]), x, p.data["target"])
                ok = str(expected) == str(result["limit"])

            elif p.kind == "sequence_limit":
                n = sp.Symbol(p.data["variable"])
                expected = sp.limit(self._to_expr(p.data["expr"]), n, sp.oo)
                ok = str(expected) == str(result["limit"])

            elif p.kind == "geometric_series_test":
                ratio = p.data["ratio"]
                ok = result["converges"] == (abs(ratio) < 1)

            elif p.kind == "p_series_test":
                p_value = p.data["p"]
                ok = result["converges"] == (p_value > 1)

            elif p.kind == "supremum_finite_set":
                ok = result["supremum"] == max(p.data["values"])

            elif p.kind == "infimum_finite_set":
                ok = result["infimum"] == min(p.data["values"])

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AnalysisAnswer):
            return f"Analysis result: {answer}"

        lines = [
            "Analysis Expert Decision",
            "------------------------",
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

    def _solve_definition(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("analysis"))

        answer = AnalysisAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual analysis query."],
            checks=["Definition retrieved from the local analysis knowledge base."],
            confidence=0.96,
            next_steps=["Ask for a limit, convergence test, or continuity check."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_limit(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        variable = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        target = p.data["target"]
        limit_value = sp.limit(expr, variable, target)

        answer = AnalysisAnswer(
            topic="limit",
            conclusion="Computed the symbolic limit.",
            result={
                "expression": str(expr),
                "variable": str(variable),
                "target": str(target),
                "limit": str(limit_value),
            },
            assumptions=["Limit is interpreted symbolically.", "One-variable limit."],
            checks=["Computed using symbolic limit engine."],
            confidence=0.97,
            next_steps=["Ask for left/right limit or epsilon-delta explanation."],
        )
        return answer, [Step("Parse expression", str(expr)), Step("Compute limit", str(limit_value))]

    def _solve_continuity_at_point(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        x = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        point = p.data["point"]

        left_limit = sp.limit(expr, x, point, dir="-")
        right_limit = sp.limit(expr, x, point, dir="+")
        value = expr.subs(x, point)
        continuous = sp.simplify(left_limit - value) == 0 and sp.simplify(right_limit - value) == 0

        answer = AnalysisAnswer(
            topic="continuity",
            conclusion="Checked continuity using left limit, right limit, and function value.",
            result={
                "expression": str(expr),
                "point": point,
                "left_limit": str(left_limit),
                "right_limit": str(right_limit),
                "value": str(value),
                "continuous": bool(continuous),
            },
            assumptions=["Function is real-valued near the point unless otherwise stated."],
            checks=["Continuous iff left limit = right limit = function value."],
            confidence=0.96,
            next_steps=["Ask for discontinuity type or derivative at the point."],
        )
        return answer, [Step("Compute one-sided limits and value", f"{left_limit}, {right_limit}, {value}")]

    def _solve_sequence_limit(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        n = sp.Symbol(p.data["variable"])
        expr = self._to_expr(p.data["expr"])
        limit_value = sp.limit(expr, n, sp.oo)
        converges = limit_value not in (sp.oo, -sp.oo, sp.zoo)

        answer = AnalysisAnswer(
            topic="sequence_convergence",
            conclusion="Computed the limit of the sequence as n approaches infinity.",
            result={"sequence": str(expr), "limit": str(limit_value), "converges": bool(converges)},
            assumptions=["Sequence is indexed by n and evaluated as n -> infinity."],
            checks=["A finite limit indicates convergence."],
            confidence=0.96,
            next_steps=["Ask for monotonicity, boundedness, or series convergence."],
        )
        return answer, [Step("Compute sequence limit", f"lim n->infinity {expr} = {limit_value}")]

    def _solve_geometric_series_test(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        ratio = p.data["ratio"]
        converges = abs(ratio) < 1

        if converges:
            sum_value = 1 / (1 - ratio)
        else:
            sum_value = None

        answer = AnalysisAnswer(
            topic="geometric_series",
            conclusion="Applied the geometric series convergence test.",
            result={"ratio": ratio, "converges": converges, "sum_if_first_term_1": sum_value},
            assumptions=["Series has form Sum r^n starting with first term 1."],
            checks=["Geometric series converges iff |r| < 1."],
            confidence=0.99,
            next_steps=["Ask for general first term a or finite geometric sum."],
        )
        return answer, [Step("Check absolute ratio", f"|r| = {abs(ratio)}; converges={converges}")]

    def _solve_p_series_test(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        p_value = p.data["p"]
        converges = p_value > 1

        answer = AnalysisAnswer(
            topic="p_series",
            conclusion="Applied the p-series convergence test.",
            result={"p": p_value, "converges": converges},
            assumptions=["Series has form Sum 1/n^p."],
            checks=["p-series converges iff p > 1."],
            confidence=0.99,
            next_steps=["Ask for comparison test or integral test."],
        )
        return answer, [Step("Check p value", f"p={p_value}; converges={converges}")]

    def _solve_ratio_test_concept(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        result = {
            "test": "ratio test",
            "formula": "L = lim |a_(n+1) / a_n|",
            "converges_if": "L < 1",
            "diverges_if": "L > 1 or L = infinity",
            "inconclusive_if": "L = 1",
        }

        answer = AnalysisAnswer(
            topic="ratio_test",
            conclusion="Returned the ratio test decision rule.",
            result=result,
            assumptions=["A specific sequence of terms was not parsed for full symbolic ratio evaluation."],
            checks=["Standard ratio test conditions included."],
            confidence=0.93,
            next_steps=["Provide a_n explicitly for symbolic ratio-test computation."],
        )
        return answer, [Step("Explain ratio test", str(result))]

    def _solve_absolute_convergence_concept(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        result = {
            "definition": "A series Sum a_n is absolutely convergent if Sum |a_n| converges.",
            "important_fact": "Absolute convergence implies convergence.",
            "conditional_convergence": (
                "If Sum a_n converges but Sum |a_n| diverges, the series is conditionally convergent."
            ),
        }

        answer = AnalysisAnswer(
            topic="absolute_convergence",
            conclusion="Explained absolute and conditional convergence.",
            result=result,
            assumptions=["Conceptual convergence query."],
            checks=["Included absolute and conditional distinction."],
            confidence=0.94,
            next_steps=["Ask for alternating series test or comparison test."],
        )
        return answer, [Step("Explain absolute convergence", str(result))]

    def _solve_supremum(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        values = p.data["values"]
        if not values:
            raise ValueError("Supremum of empty finite set is not defined here.")

        sup = max(values)

        answer = AnalysisAnswer(
            topic="supremum",
            conclusion="Computed supremum of a finite set.",
            result={"values": values, "supremum": sup},
            assumptions=["Finite numeric set."],
            checks=["For a finite set, supremum equals maximum."],
            confidence=0.99,
            next_steps=["Ask for supremum of an interval or infinite set."],
        )
        return answer, [Step("Take maximum", str(sup))]

    def _solve_infimum(self, p: AnalysisProblem) -> tuple[AnalysisAnswer, list[Step]]:
        values = p.data["values"]
        if not values:
            raise ValueError("Infimum of empty finite set is not defined here.")

        inf = min(values)

        answer = AnalysisAnswer(
            topic="infimum",
            conclusion="Computed infimum of a finite set.",
            result={"values": values, "infimum": inf},
            assumptions=["Finite numeric set."],
            checks=["For a finite set, infimum equals minimum."],
            confidence=0.99,
            next_steps=["Ask for infimum of an interval or infinite set."],
        )
        return answer, [Step("Take minimum", str(inf))]

    def _coerce(self, problem: dict[str, Any]) -> AnalysisProblem:
        if isinstance(problem, AnalysisProblem):
            return problem
        return AnalysisProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    def _to_expr(self, expression: str) -> sp.Expr:
        normalized = expression.replace("^", "**")
        return parse_expr(
            normalized,
            transformations=standard_transformations
            + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("**", "^").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _extract_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start)
        end_index = low.find(end)

        if start_index == -1 or end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not extract expression between {start!r} and {end!r}.")

        return raw[start_index + len(start) : end_index]

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(phrase, "", result, flags=re.IGNORECASE)
        if " at " in result.lower():
            result = re.split(r"\s+at\s+", result, maxsplit=1, flags=re.IGNORECASE)[0]
        return result.strip(" :")

    @staticmethod
    def _parse_limit_target(query: str) -> tuple[str, Any]:
        match = re.search(r"as\s+([a-zA-Z]+)\s+(?:to|->)\s+([a-zA-Z0-9\.\-\+]+)", query)
        if not match:
            raise ValueError("Limit query must specify target like 'as x to 0'.")

        variable = match.group(1)
        target_text = match.group(2)

        if target_text in {"infinity", "inf", "oo"}:
            target: Any = sp.oo
        elif target_text in {"-infinity", "-inf", "-oo"}:
            target = -sp.oo
        else:
            target = float(target_text)
            if target.is_integer():
                target = int(target)

        return variable, target

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "real analysis": "real_analysis",
            "complex analysis": "complex_analysis",
            "functional analysis": "functional_analysis",
            "epsilon delta": "epsilon_delta",
            "epsilon-delta": "epsilon_delta",
            "limit": "limit",
            "continuity": "continuity",
            "continuous": "continuity",
            "convergence": "convergence",
            "sequence": "sequence",
            "series": "series",
            "supremum": "supremum",
            "infimum": "infimum",
            "bounded": "boundedness",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "analysis"

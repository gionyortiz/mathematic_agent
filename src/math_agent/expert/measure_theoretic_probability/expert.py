"""Measure-Theoretic Probability expert module."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from src.math_agent.expert.base import ExpertModule, Step
from .knowledge import KNOWLEDGE, RELATED, notes_for


@dataclass(frozen=True)
class MeasureTheoreticProbabilityProblem:
    kind: str
    raw: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MeasureTheoreticProbabilityAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]


class MeasureTheoreticProbabilityExpert(ExpertModule):
    """Expert for measure-theoretic probability fundamentals."""

    name = "measure_theoretic_probability"
    description = "Expert for sigma-algebras, probability measure rules, conditional probability, Bayes, expectation, variance, and related inequalities."

    def _build_knowledge(self) -> dict[str, str]:
        return KNOWLEDGE

    def examples(self) -> list[str]:
        return [
            "conditional probability p_ab 0.2 p_b 0.5",
            "bayes theorem p_b_a 0.8 p_a 0.3 p_b 0.4",
            "expectation discrete values 1 2 3 probs 0.2 0.3 0.5",
            "variance discrete values 1 2 3 probs 0.2 0.3 0.5",
            "markov inequality ex 10 a 25",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        keys = [
            "measure theoretic",
            "sigma algebra",
            "probability space",
            "conditional probability",
            "bayes",
            "expectation",
            "variance",
            "markov inequality",
            "law total probability",
            "independence",
            "complement",
            "union probability",
            "definition",
            "define",
        ]
        return 0.95 if any(k in q for k in keys) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        q = self._normalize(query)
        raw = query

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "measure_theoretic_probability"})

        if self._mentions(q, "probability space"):
            return self._mk("probability_space", raw, {})

        if self._mentions(q, "sigma algebra membership", "sigma-algebra membership"):
            return self._mk(
                "sigma_algebra_membership",
                raw,
                {
                    "contains_empty": self._extract_optional_bool_after(q, ("contains_empty", "empty")),
                    "closed_complement": self._extract_optional_bool_after(q, ("closed_complement", "complement")),
                    "closed_countable_unions": self._extract_optional_bool_after(q, ("closed_countable_unions", "unions")),
                },
            )

        if self._mentions(q, "event probability"):
            return self._mk("event_probability", raw, {"p_a": self._extract_optional_number_after(q, ("p_a", "p"))})

        if self._mentions(q, "complement probability", "complement rule"):
            return self._mk("complement_probability", raw, {"p_a": self._extract_optional_number_after(q, ("p_a", "p"))})

        if self._mentions(q, "union probability", "union rule"):
            return self._mk(
                "union_probability",
                raw,
                {
                    "p_a": self._extract_optional_number_after(q, ("p_a",)),
                    "p_b": self._extract_optional_number_after(q, ("p_b",)),
                    "p_ab": self._extract_optional_number_after(q, ("p_ab", "p_intersection")),
                },
            )

        if self._mentions(q, "conditional probability"):
            return self._mk(
                "conditional_probability",
                raw,
                {
                    "p_ab": self._extract_optional_number_after(q, ("p_ab", "p_intersection")),
                    "p_b": self._extract_optional_number_after(q, ("p_b",)),
                },
            )

        if self._mentions(q, "independence"):
            return self._mk(
                "independence_check",
                raw,
                {
                    "p_a": self._extract_optional_number_after(q, ("p_a",)),
                    "p_b": self._extract_optional_number_after(q, ("p_b",)),
                    "p_ab": self._extract_optional_number_after(q, ("p_ab", "p_intersection")),
                },
            )

        if self._mentions(q, "bayes"):
            return self._mk(
                "bayes_theorem",
                raw,
                {
                    "p_b_a": self._extract_optional_number_after(q, ("p_b_a", "likelihood")),
                    "p_a": self._extract_optional_number_after(q, ("p_a", "prior")),
                    "p_b": self._extract_optional_number_after(q, ("p_b", "evidence")),
                },
            )

        if self._mentions(q, "law total probability", "total probability"):
            cond = self._extract_list_between_labels(q, "conds", "priors")
            priors = self._extract_list_after_label(q, "priors")
            return self._mk("law_total_probability", raw, {"conds": cond, "priors": priors})

        if self._mentions(q, "expectation discrete", "expected value discrete"):
            values = self._extract_list_between_labels(q, "values", "probs")
            probs = self._extract_list_after_label(q, "probs")
            return self._mk("expectation_discrete", raw, {"values": values, "probs": probs})

        if self._mentions(q, "variance discrete"):
            values = self._extract_list_between_labels(q, "values", "probs")
            probs = self._extract_list_after_label(q, "probs")
            return self._mk("variance_discrete", raw, {"values": values, "probs": probs})

        if self._mentions(q, "indicator expectation"):
            return self._mk("indicator_expectation", raw, {"p_a": self._extract_optional_number_after(q, ("p_a", "p"))})

        if self._mentions(q, "linearity expectation"):
            return self._mk(
                "linearity_expectation",
                raw,
                {
                    "a": self._extract_optional_number_after(q, ("a",)),
                    "ex": self._extract_optional_number_after(q, ("ex",)),
                    "b": self._extract_optional_number_after(q, ("b",)),
                    "ey": self._extract_optional_number_after(q, ("ey",)),
                    "c": self._extract_optional_number_after(q, ("c",), 0.0),
                },
            )

        if self._mentions(q, "markov inequality"):
            return self._mk(
                "markov_inequality",
                raw,
                {
                    "ex": self._extract_optional_number_after(q, ("ex",)),
                    "a": self._extract_optional_number_after(q, ("a",)),
                },
            )

        return self._mk("unknown", raw, {})

    def solve(self, problem: dict[str, Any]) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "probability_space": self._solve_probability_space,
            "sigma_algebra_membership": self._solve_sigma_algebra_membership,
            "event_probability": self._solve_event_probability,
            "complement_probability": self._solve_complement_probability,
            "union_probability": self._solve_union_probability,
            "conditional_probability": self._solve_conditional_probability,
            "independence_check": self._solve_independence_check,
            "bayes_theorem": self._solve_bayes_theorem,
            "law_total_probability": self._solve_law_total_probability,
            "expectation_discrete": self._solve_expectation_discrete,
            "variance_discrete": self._solve_variance_discrete,
            "indicator_expectation": self._solve_indicator_expectation,
            "linearity_expectation": self._solve_linearity_expectation,
            "markov_inequality": self._solve_markov_inequality,
        }
        if p.kind not in handlers:
            return self._answer("unknown", "Could not classify measure-theoretic probability problem", {"error": "Unknown problem kind"}), [
                Step("Unrecognized problem type", f"Kind: {p.kind}")
            ]
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MeasureTheoreticProbabilityAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            if key not in answer.result:
                return False, 0.0
            actual = answer.result[key]
            exp = expected["value"]
            if isinstance(actual, (int, float)) and isinstance(exp, (int, float)):
                return math.isclose(float(actual), float(exp), rel_tol=1e-8, abs_tol=1e-8), 0.95
            return actual == exp, 0.95
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        p = self._coerce(problem)
        if not isinstance(answer, MeasureTheoreticProbabilityAnswer):
            return "Invalid answer format"
        step_text = "\n".join(f"- {s.description}: {s.expression}" if s.expression else f"- {s.description}" for s in steps)
        notes_text = "\n".join(f"- {n}" for n in notes_for(p.kind))
        return f"{KNOWLEDGE.get(p.kind, '')}\n\nSteps:\n{step_text}\n\nNotes:\n{notes_text}\n\nResult: {answer.conclusion}"

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        keys = RELATED.get(p.kind, ["measure_theoretic_probability"])
        return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

    def _coerce(self, problem: dict[str, Any]) -> MeasureTheoreticProbabilityProblem:
        if isinstance(problem, MeasureTheoreticProbabilityProblem):
            return problem
        return MeasureTheoreticProbabilityProblem(problem.get("kind", ""), problem.get("raw", ""), problem.get("data", {}))

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any]) -> MeasureTheoreticProbabilityAnswer:
        return MeasureTheoreticProbabilityAnswer(topic=topic, conclusion=conclusion, result=result)

    def _expected_value(self, p: MeasureTheoreticProbabilityProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            return {"key": "topic", "value": "measure_theoretic_probability"}

        if p.kind == "probability_space":
            return {"key": "valid", "value": True}

        if p.kind == "sigma_algebra_membership":
            c0 = d.get("contains_empty")
            cc = d.get("closed_complement")
            cu = d.get("closed_countable_unions")
            if None not in (c0, cc, cu):
                return {"key": "is_sigma_algebra", "value": bool(c0 and cc and cu)}

        if p.kind == "event_probability" and d.get("p_a") is not None:
            return {"key": "probability", "value": d["p_a"]}

        if p.kind == "complement_probability" and d.get("p_a") is not None:
            return {"key": "complement_probability", "value": 1.0 - d["p_a"]}

        if p.kind == "union_probability":
            if None not in (d.get("p_a"), d.get("p_b"), d.get("p_ab")):
                return {"key": "union_probability", "value": d["p_a"] + d["p_b"] - d["p_ab"]}

        if p.kind == "conditional_probability":
            if None not in (d.get("p_ab"), d.get("p_b")) and d["p_b"] != 0:
                return {"key": "conditional_probability", "value": d["p_ab"] / d["p_b"]}

        if p.kind == "independence_check":
            if None not in (d.get("p_a"), d.get("p_b"), d.get("p_ab")):
                return {"key": "is_independent", "value": math.isclose(d["p_ab"], d["p_a"] * d["p_b"], rel_tol=1e-8, abs_tol=1e-8)}

        if p.kind == "bayes_theorem":
            if None not in (d.get("p_b_a"), d.get("p_a"), d.get("p_b")) and d["p_b"] != 0:
                return {"key": "bayes_probability", "value": (d["p_b_a"] * d["p_a"]) / d["p_b"]}

        if p.kind == "law_total_probability":
            conds = d.get("conds") or []
            priors = d.get("priors") or []
            if len(conds) == len(priors) and len(conds) > 0:
                return {"key": "total_probability", "value": sum(c * p0 for c, p0 in zip(conds, priors))}

        if p.kind == "expectation_discrete":
            vals = d.get("values") or []
            probs = d.get("probs") or []
            if len(vals) == len(probs) and len(vals) > 0:
                return {"key": "expectation", "value": sum(v * p0 for v, p0 in zip(vals, probs))}

        if p.kind == "variance_discrete":
            vals = d.get("values") or []
            probs = d.get("probs") or []
            if len(vals) == len(probs) and len(vals) > 0:
                ex = sum(v * p0 for v, p0 in zip(vals, probs))
                ex2 = sum((v * v) * p0 for v, p0 in zip(vals, probs))
                return {"key": "variance", "value": ex2 - ex * ex}

        if p.kind == "indicator_expectation" and d.get("p_a") is not None:
            return {"key": "indicator_expectation", "value": d["p_a"]}

        if p.kind == "linearity_expectation":
            if None not in (d.get("a"), d.get("ex"), d.get("b"), d.get("ey"), d.get("c")):
                return {"key": "linear_expectation", "value": d["a"] * d["ex"] + d["b"] * d["ey"] + d["c"]}

        if p.kind == "markov_inequality":
            if None not in (d.get("ex"), d.get("a")) and d["a"] > 0:
                return {"key": "markov_upper_bound", "value": d["ex"] / d["a"]}

        raise ValueError("Not enough information for verification")

    def _solve_definition(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        _ = p
        return self._answer("definition", "Retrieved measure-theoretic probability definition", {"topic": "measure_theoretic_probability"}), [
            Step("Definition lookup", "Retrieved from knowledge base")
        ]

    def _solve_probability_space(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        _ = p
        return self._answer("probability_space", "Provided probability space structure", {"valid": True, "triple": "(Omega, F, P)"}), [
            Step("State formal object", "Probability space is (Omega, F, P)")
        ]

    def _solve_sigma_algebra_membership(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        d = p.data
        c0 = d.get("contains_empty")
        cc = d.get("closed_complement")
        cu = d.get("closed_countable_unions")
        if None in (c0, cc, cu):
            return self._answer("sigma_algebra_membership", "Could not determine sigma-algebra membership", {"error": "Need all closure flags"}), [
                Step("Cannot compute", "Need contains_empty, closed_complement, closed_countable_unions")
            ]
        ok = bool(c0 and cc and cu)
        return self._answer("sigma_algebra_membership", "Evaluated sigma-algebra conditions", {"is_sigma_algebra": ok}), [
            Step("Check sigma-algebra axioms", f"Result = {ok}")
        ]

    def _solve_event_probability(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        pa = p.data.get("p_a")
        if pa is None:
            return self._answer("event_probability", "Could not report event probability", {"error": "Need p_a"}), [Step("Cannot compute", "Missing p_a")]
        return self._answer("event_probability", "Reported event probability", {"probability": pa}), [Step("Use given measure", f"P(A) = {pa}")]

    def _solve_complement_probability(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        pa = p.data.get("p_a")
        if pa is None:
            return self._answer("complement_probability", "Could not compute complement probability", {"error": "Need p_a"}), [Step("Cannot compute", "Missing p_a")]
        val = 1.0 - pa
        return self._answer("complement_probability", "Computed complement probability", {"complement_probability": val}), [Step("Apply complement rule", f"1 - P(A) = {val}")]

    def _solve_union_probability(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        d = p.data
        if None in (d.get("p_a"), d.get("p_b"), d.get("p_ab")):
            return self._answer("union_probability", "Could not compute union probability", {"error": "Need p_a, p_b, p_ab"}), [Step("Cannot compute", "Missing inputs")]
        val = d["p_a"] + d["p_b"] - d["p_ab"]
        return self._answer("union_probability", "Computed union probability", {"union_probability": val}), [Step("Apply union formula", f"P(A)+P(B)-P(A∩B) = {val}")]

    def _solve_conditional_probability(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        pab = p.data.get("p_ab")
        pb = p.data.get("p_b")
        if pab is None or pb in (None, 0):
            return self._answer("conditional_probability", "Could not compute conditional probability", {"error": "Need p_ab and nonzero p_b"}), [Step("Cannot compute", "Invalid denominator")]
        val = pab / pb
        return self._answer("conditional_probability", "Computed conditional probability", {"conditional_probability": val}), [Step("Apply conditional formula", f"P(A|B)=P(A∩B)/P(B)={val}")]

    def _solve_independence_check(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        d = p.data
        if None in (d.get("p_a"), d.get("p_b"), d.get("p_ab")):
            return self._answer("independence_check", "Could not check independence", {"error": "Need p_a, p_b, p_ab"}), [Step("Cannot compute", "Missing inputs")]
        ok = math.isclose(d["p_ab"], d["p_a"] * d["p_b"], rel_tol=1e-8, abs_tol=1e-8)
        return self._answer("independence_check", "Checked independence", {"is_independent": ok}), [Step("Compare P(A∩B) and P(A)P(B)", f"Result = {ok}")]

    def _solve_bayes_theorem(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        d = p.data
        if None in (d.get("p_b_a"), d.get("p_a"), d.get("p_b")) or d["p_b"] == 0:
            return self._answer("bayes_theorem", "Could not compute Bayes probability", {"error": "Need p_b_a, p_a, nonzero p_b"}), [Step("Cannot compute", "Invalid denominator")]
        val = (d["p_b_a"] * d["p_a"]) / d["p_b"]
        return self._answer("bayes_theorem", "Computed Bayes posterior", {"bayes_probability": val}), [Step("Apply Bayes theorem", f"P(A|B)={val}")]

    def _solve_law_total_probability(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        conds = p.data.get("conds") or []
        priors = p.data.get("priors") or []
        if len(conds) != len(priors) or len(conds) == 0:
            return self._answer("law_total_probability", "Could not compute total probability", {"error": "Need matching conds/priors lists"}), [Step("Cannot compute", "Invalid lists")]
        val = sum(c * pr for c, pr in zip(conds, priors))
        return self._answer("law_total_probability", "Computed total probability", {"total_probability": val}), [Step("Apply total probability", f"sum_i P(A|B_i)P(B_i)={val}")]

    def _solve_expectation_discrete(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        vals = p.data.get("values") or []
        probs = p.data.get("probs") or []
        if len(vals) != len(probs) or len(vals) == 0:
            return self._answer("expectation_discrete", "Could not compute expectation", {"error": "Need matching values/probs lists"}), [Step("Cannot compute", "Invalid lists")]
        ex = sum(v * pr for v, pr in zip(vals, probs))
        return self._answer("expectation_discrete", "Computed expectation", {"expectation": ex}), [Step("Apply discrete expectation", f"E[X]=sum x p(x)={ex}")]

    def _solve_variance_discrete(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        vals = p.data.get("values") or []
        probs = p.data.get("probs") or []
        if len(vals) != len(probs) or len(vals) == 0:
            return self._answer("variance_discrete", "Could not compute variance", {"error": "Need matching values/probs lists"}), [Step("Cannot compute", "Invalid lists")]
        ex = sum(v * pr for v, pr in zip(vals, probs))
        ex2 = sum((v * v) * pr for v, pr in zip(vals, probs))
        var = ex2 - ex * ex
        return self._answer("variance_discrete", "Computed variance", {"variance": var}), [Step("Apply variance identity", f"E[X^2]-E[X]^2={var}")]

    def _solve_indicator_expectation(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        pa = p.data.get("p_a")
        if pa is None:
            return self._answer("indicator_expectation", "Could not compute indicator expectation", {"error": "Need p_a"}), [Step("Cannot compute", "Missing p_a")]
        return self._answer("indicator_expectation", "Computed indicator expectation", {"indicator_expectation": pa}), [Step("Use E[1_A]=P(A)", f"E[1_A]={pa}")]

    def _solve_linearity_expectation(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        d = p.data
        if None in (d.get("a"), d.get("ex"), d.get("b"), d.get("ey"), d.get("c")):
            return self._answer("linearity_expectation", "Could not apply linearity", {"error": "Need a, ex, b, ey, c"}), [Step("Cannot compute", "Missing parameters")]
        val = d["a"] * d["ex"] + d["b"] * d["ey"] + d["c"]
        return self._answer("linearity_expectation", "Applied linearity of expectation", {"linear_expectation": val}), [Step("Apply linearity", f"aE[X]+bE[Y]+c={val}")]

    def _solve_markov_inequality(self, p: MeasureTheoreticProbabilityProblem) -> tuple[MeasureTheoreticProbabilityAnswer, list[Step]]:
        ex = p.data.get("ex")
        a = p.data.get("a")
        if ex is None or a in (None, 0) or a < 0:
            return self._answer("markov_inequality", "Could not compute Markov bound", {"error": "Need ex and positive a"}), [Step("Cannot compute", "Invalid a")]
        bound = ex / a
        return self._answer("markov_inequality", "Computed Markov upper bound", {"markov_upper_bound": bound}), [Step("Apply Markov inequality", f"P(X>=a)<=E[X]/a={bound}")]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _mk(kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        return {"kind": kind, "raw": raw, "data": data}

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
    def _extract_optional_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float | None:
        try:
            return MeasureTheoreticProbabilityExpert._extract_number_after(query, anchors, default)
        except Exception:
            return default

    @staticmethod
    def _extract_optional_bool_after(query: str, anchors: tuple[str, ...]) -> bool | None:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(true|false)", query, flags=re.IGNORECASE)
            if m:
                return m.group(1).lower() == "true"
        return None

    @staticmethod
    def _extract_list_after_label(query: str, label: str) -> list[float]:
        m = re.search(rf"\b{re.escape(label)}\b\s*(.*)$", query, flags=re.IGNORECASE)
        if not m:
            return []
        tail = m.group(1)
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", tail, flags=re.IGNORECASE)
        return [float(x) for x in nums]

    @staticmethod
    def _extract_list_between_labels(query: str, start_label: str, end_label: str) -> list[float]:
        m = re.search(
            rf"\b{re.escape(start_label)}\b\s*(.*?)\s*(?=\b{re.escape(end_label)}\b|$)",
            query,
            flags=re.IGNORECASE,
        )
        if not m:
            return []
        segment = m.group(1)
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", segment, flags=re.IGNORECASE)
        return [float(x) for x in nums]

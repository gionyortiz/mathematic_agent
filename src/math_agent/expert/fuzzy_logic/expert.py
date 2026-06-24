"""Fuzzy Logic Expert Agent.

Complete fuzzy-logic reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FuzzyLogicProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FuzzyLogicAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FuzzyLogicExpert(ExpertModule):
    name = "fuzzy_logic"
    description = (
        "Fuzzy logic expert for membership functions, fuzzy operators, Mamdani inference, "
        "defuzzification, relation composition, similarity, alpha-cuts, and fuzzy entropy."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define fuzzy logic",
            "triangular membership x 4 a 0 b 5 c 10",
            "trapezoidal membership x 6 a 0 b 3 c 7 d 10",
            "gaussian membership x 1 mean 0 sigma 2",
            "fuzzy and mu1 0.3 mu2 0.8",
            "fuzzy or mu1 0.3 mu2 0.8",
            "fuzzy not mu 0.2",
            "algebraic product mu1 0.4 mu2 0.5",
            "algebraic sum mu1 0.4 mu2 0.5",
            "mamdani rule antecedent 0.7 consequent 0.9",
            "centroid defuzzification x 0 1 2 mu 0.2 0.6 0.2",
            "weighted average defuzzification values 10 20 30 weights 1 2 1",
            "max min composition matrix_a 0.2 0.7 ; 0.5 0.9 matrix_b 0.6 0.1 ; 0.8 0.4",
            "jaccard similarity a 0.2 0.8 0.4 b 0.1 0.7 0.6",
            "alpha cut alpha 0.5 set 0.2 0.8 0.5",
            "fuzzy entropy set 0.1 0.5 0.9",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "fuzzy logic",
            "membership",
            "triangular",
            "trapezoidal",
            "gaussian",
            "fuzzy and",
            "fuzzy or",
            "fuzzy not",
            "algebraic product",
            "algebraic sum",
            "mamdani",
            "defuzzification",
            "max min composition",
            "jaccard similarity",
            "alpha cut",
            "fuzzy entropy",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "weighted average defuzzification"):
            return self._mk(
                "weighted_average_defuzzification",
                raw,
                {
                    "values": self._extract_vector_after(q, "values"),
                    "weights": self._extract_vector_after(q, "weights"),
                },
            )

        if self._mentions(q, "centroid defuzzification"):
            return self._mk(
                "centroid_defuzzification",
                raw,
                {
                    "x": self._extract_vector_after(q, "x"),
                    "mu": self._extract_vector_after(q, "mu"),
                },
            )

        if self._mentions(q, "max min composition"):
            return self._mk(
                "max_min_composition",
                raw,
                {
                    "matrix_a": self._extract_matrix_after(q, "matrix_a"),
                    "matrix_b": self._extract_matrix_after(q, "matrix_b"),
                },
            )

        if self._mentions(q, "triangular membership"):
            return self._mk(
                "triangular_membership",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            )

        if self._mentions(q, "trapezoidal membership"):
            return self._mk(
                "trapezoidal_membership",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                    "d": self._extract_number_after(q, ("d",)),
                },
            )

        if self._mentions(q, "gaussian membership"):
            return self._mk(
                "gaussian_membership",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "mean": self._extract_number_after(q, ("mean", "mu")),
                    "sigma": self._extract_positive_number_after(q, ("sigma", "sd")),
                },
            )

        if self._mentions(q, "fuzzy and"):
            return self._mk(
                "fuzzy_and",
                raw,
                {
                    "mu1": self._extract_probability_after(q, ("mu1", "a")),
                    "mu2": self._extract_probability_after(q, ("mu2", "b")),
                },
            )

        if self._mentions(q, "fuzzy or"):
            return self._mk(
                "fuzzy_or",
                raw,
                {
                    "mu1": self._extract_probability_after(q, ("mu1", "a")),
                    "mu2": self._extract_probability_after(q, ("mu2", "b")),
                },
            )

        if self._mentions(q, "fuzzy not"):
            return self._mk("fuzzy_not", raw, {"mu": self._extract_probability_after(q, ("mu", "a"))})

        if self._mentions(q, "algebraic product"):
            return self._mk(
                "algebraic_product",
                raw,
                {
                    "mu1": self._extract_probability_after(q, ("mu1", "a")),
                    "mu2": self._extract_probability_after(q, ("mu2", "b")),
                },
            )

        if self._mentions(q, "algebraic sum"):
            return self._mk(
                "algebraic_sum",
                raw,
                {
                    "mu1": self._extract_probability_after(q, ("mu1", "a")),
                    "mu2": self._extract_probability_after(q, ("mu2", "b")),
                },
            )

        if self._mentions(q, "mamdani rule"):
            return self._mk(
                "mamdani_rule",
                raw,
                {
                    "antecedent": self._extract_probability_after(q, ("antecedent", "rule", "mu1")),
                    "consequent": self._extract_probability_after(q, ("consequent", "mu2")),
                },
            )

        if self._mentions(q, "jaccard similarity"):
            return self._mk(
                "jaccard_similarity",
                raw,
                {
                    "a": self._extract_vector_after(q, "a"),
                    "b": self._extract_vector_after(q, "b"),
                },
            )

        if self._mentions(q, "alpha cut"):
            return self._mk(
                "alpha_cut",
                raw,
                {
                    "alpha": self._extract_probability_after(q, ("alpha",)),
                    "set": self._extract_vector_after(q, "set"),
                },
            )

        if self._mentions(q, "fuzzy entropy"):
            return self._mk("fuzzy_entropy", raw, {"set": self._extract_vector_after(q, "set")})

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse fuzzy logic query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "triangular_membership": self._solve_triangular_membership,
            "trapezoidal_membership": self._solve_trapezoidal_membership,
            "gaussian_membership": self._solve_gaussian_membership,
            "fuzzy_and": self._solve_fuzzy_and,
            "fuzzy_or": self._solve_fuzzy_or,
            "fuzzy_not": self._solve_fuzzy_not,
            "algebraic_product": self._solve_algebraic_product,
            "algebraic_sum": self._solve_algebraic_sum,
            "mamdani_rule": self._solve_mamdani_rule,
            "centroid_defuzzification": self._solve_centroid_defuzzification,
            "weighted_average_defuzzification": self._solve_weighted_average_defuzzification,
            "max_min_composition": self._solve_max_min_composition,
            "jaccard_similarity": self._solve_jaccard_similarity,
            "alpha_cut": self._solve_alpha_cut,
            "fuzzy_entropy": self._solve_fuzzy_entropy,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown fuzzy logic kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FuzzyLogicAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._vector_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FuzzyLogicAnswer):
            return f"Fuzzy logic result: {answer}"

        lines = [
            "Fuzzy Logic Expert Decision",
            "----------------------------",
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
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("fuzzy_logic"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_triangular_membership(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        x = p.data["x"]
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        if not (a <= b <= c):
            raise ValueError("Require a <= b <= c for triangular membership.")
        mu = self._triangular_mu(x, a, b, c)
        answer = self._answer("triangular_membership", "Computed triangular membership degree.", {"mu": mu}, 0.99)
        return answer, [Step("Apply piecewise triangular membership function", str(mu))]

    def _solve_trapezoidal_membership(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        x = p.data["x"]
        a = p.data["a"]
        b = p.data["b"]
        c = p.data["c"]
        d = p.data["d"]
        if not (a <= b <= c <= d):
            raise ValueError("Require a <= b <= c <= d for trapezoidal membership.")
        mu = self._trapezoidal_mu(x, a, b, c, d)
        answer = self._answer("trapezoidal_membership", "Computed trapezoidal membership degree.", {"mu": mu}, 0.99)
        return answer, [Step("Apply piecewise trapezoidal membership function", str(mu))]

    def _solve_gaussian_membership(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        x = p.data["x"]
        mean = p.data["mean"]
        sigma = p.data["sigma"]
        mu = math.exp(-((x - mean) ** 2) / (2 * sigma * sigma))
        answer = self._answer("gaussian_membership", "Computed Gaussian membership degree.", {"mu": mu}, 0.99)
        return answer, [Step("Use exp(-((x-mean)^2)/(2*sigma^2))", str(mu))]

    def _solve_fuzzy_and(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        value = min(p.data["mu1"], p.data["mu2"])
        answer = self._answer("fuzzy_and", "Computed fuzzy AND using min t-norm.", {"value": value}, 0.99)
        return answer, [Step("AND = min(mu1, mu2)", str(value))]

    def _solve_fuzzy_or(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        value = max(p.data["mu1"], p.data["mu2"])
        answer = self._answer("fuzzy_or", "Computed fuzzy OR using max s-norm.", {"value": value}, 0.99)
        return answer, [Step("OR = max(mu1, mu2)", str(value))]

    def _solve_fuzzy_not(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        value = 1 - p.data["mu"]
        answer = self._answer("fuzzy_not", "Computed fuzzy complement.", {"value": value}, 0.99)
        return answer, [Step("NOT = 1 - mu", str(value))]

    def _solve_algebraic_product(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        value = p.data["mu1"] * p.data["mu2"]
        answer = self._answer("algebraic_product", "Computed algebraic product t-norm.", {"value": value}, 0.99)
        return answer, [Step("Product t-norm = mu1*mu2", str(value))]

    def _solve_algebraic_sum(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        mu1 = p.data["mu1"]
        mu2 = p.data["mu2"]
        value = mu1 + mu2 - mu1 * mu2
        answer = self._answer("algebraic_sum", "Computed algebraic sum s-norm.", {"value": value}, 0.99)
        return answer, [Step("Algebraic sum = mu1 + mu2 - mu1*mu2", str(value))]

    def _solve_mamdani_rule(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        activation = min(p.data["antecedent"], p.data["consequent"])
        answer = self._answer("mamdani_rule", "Computed Mamdani rule activation by clipping consequent.", {"activation": activation}, 0.98)
        return answer, [Step("Activation = min(antecedent, consequent)", str(activation))]

    def _solve_centroid_defuzzification(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        x = p.data["x"]
        mu = p.data["mu"]
        self._validate_same_length(x, mu, "x", "mu")
        denom = sum(mu)
        if denom <= self.EPSILON:
            raise ValueError("Sum of memberships must be positive for centroid defuzzification.")
        value = sum(x_i * mu_i for x_i, mu_i in zip(x, mu)) / denom
        answer = self._answer("centroid_defuzzification", "Computed centroid defuzzification.", {"value": value}, 0.99)
        return answer, [Step("Centroid = sum(x_i*mu_i)/sum(mu_i)", str(value))]

    def _solve_weighted_average_defuzzification(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        values = p.data["values"]
        weights = p.data["weights"]
        self._validate_same_length(values, weights, "values", "weights")
        denom = sum(weights)
        if denom <= self.EPSILON:
            raise ValueError("Sum of weights must be positive.")
        crisp = sum(v * w for v, w in zip(values, weights)) / denom
        answer = self._answer(
            "weighted_average_defuzzification",
            "Computed weighted-average defuzzification.",
            {"value": crisp},
            0.99,
        )
        return answer, [Step("Weighted average = sum(v_i*w_i)/sum(w_i)", str(crisp))]

    def _solve_max_min_composition(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        a = p.data["matrix_a"]
        b = p.data["matrix_b"]
        if not a or not b or not a[0] or not b[0]:
            raise ValueError("Input matrices must be non-empty.")
        if len(a[0]) != len(b):
            raise ValueError("Inner dimensions must agree for max-min composition.")

        rows = len(a)
        inner = len(b)
        cols = len(b[0])
        out = [[0.0 for _ in range(cols)] for _ in range(rows)]
        for i in range(rows):
            for j in range(cols):
                out[i][j] = max(min(a[i][k], b[k][j]) for k in range(inner))

        answer = self._answer("max_min_composition", "Computed max-min fuzzy relation composition.", {"composition": out}, 0.98)
        return answer, [Step("(A o B)_ij = max_k min(A_ik, B_kj)", str(out))]

    def _solve_jaccard_similarity(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        self._validate_same_length(a, b, "a", "b")
        num = sum(min(x, y) for x, y in zip(a, b))
        den = sum(max(x, y) for x, y in zip(a, b))
        value = 1.0 if den <= self.EPSILON else num / den
        answer = self._answer("jaccard_similarity", "Computed fuzzy Jaccard similarity.", {"value": value}, 0.99)
        return answer, [Step("J = sum min(Ai,Bi)/sum max(Ai,Bi)", str(value))]

    def _solve_alpha_cut(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        alpha = p.data["alpha"]
        values = p.data["set"]
        indices = [i for i, mu in enumerate(values) if mu >= alpha]
        answer = self._answer("alpha_cut", "Computed alpha-cut index set.", {"indices": indices}, 0.99)
        return answer, [Step("Keep indices with membership >= alpha", str(indices))]

    def _solve_fuzzy_entropy(self, p: FuzzyLogicProblem) -> tuple[FuzzyLogicAnswer, list[Step]]:
        values = p.data["set"]
        ent = 0.0
        for mu in values:
            mu = min(1.0, max(0.0, mu))
            if mu > self.EPSILON and (1 - mu) > self.EPSILON:
                ent += -(mu * math.log2(mu) + (1 - mu) * math.log2(1 - mu))
        value = ent / len(values)
        answer = self._answer("fuzzy_entropy", "Computed average binary fuzzy entropy.", {"value": value}, 0.98)
        return answer, [Step("Average binary entropy over memberships", str(value))]

    def _expected_value(self, p: FuzzyLogicProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("fuzzy_logic"))}
        if p.kind == "triangular_membership":
            return {"key": "mu", "value": self._triangular_mu(d["x"], d["a"], d["b"], d["c"])}
        if p.kind == "trapezoidal_membership":
            return {"key": "mu", "value": self._trapezoidal_mu(d["x"], d["a"], d["b"], d["c"], d["d"])}
        if p.kind == "gaussian_membership":
            v = math.exp(-((d["x"] - d["mean"]) ** 2) / (2 * d["sigma"] * d["sigma"]))
            return {"key": "mu", "value": v}
        if p.kind == "fuzzy_and":
            return {"key": "value", "value": min(d["mu1"], d["mu2"])}
        if p.kind == "fuzzy_or":
            return {"key": "value", "value": max(d["mu1"], d["mu2"])}
        if p.kind == "fuzzy_not":
            return {"key": "value", "value": 1 - d["mu"]}
        if p.kind == "algebraic_product":
            return {"key": "value", "value": d["mu1"] * d["mu2"]}
        if p.kind == "algebraic_sum":
            return {"key": "value", "value": d["mu1"] + d["mu2"] - d["mu1"] * d["mu2"]}
        if p.kind == "mamdani_rule":
            return {"key": "activation", "value": min(d["antecedent"], d["consequent"])}
        if p.kind == "centroid_defuzzification":
            return {"key": "value", "value": sum(x * m for x, m in zip(d["x"], d["mu"])) / sum(d["mu"])}
        if p.kind == "weighted_average_defuzzification":
            return {"key": "value", "value": sum(v * w for v, w in zip(d["values"], d["weights"])) / sum(d["weights"])}
        if p.kind == "max_min_composition":
            a = d["matrix_a"]
            b = d["matrix_b"]
            out = [[0.0 for _ in range(len(b[0]))] for _ in range(len(a))]
            for i in range(len(a)):
                for j in range(len(b[0])):
                    out[i][j] = max(min(a[i][k], b[k][j]) for k in range(len(b)))
            return {"key": "composition", "value": out}
        if p.kind == "jaccard_similarity":
            num = sum(min(x, y) for x, y in zip(d["a"], d["b"]))
            den = sum(max(x, y) for x, y in zip(d["a"], d["b"]))
            return {"key": "value", "value": 1.0 if den <= self.EPSILON else num / den}
        if p.kind == "alpha_cut":
            return {"key": "indices", "value": [i for i, mu in enumerate(d["set"]) if mu >= d["alpha"]]}
        if p.kind == "fuzzy_entropy":
            ent = 0.0
            for mu in d["set"]:
                mu = min(1.0, max(0.0, mu))
                if mu > self.EPSILON and (1 - mu) > self.EPSILON:
                    ent += -(mu * math.log2(mu) + (1 - mu) * math.log2(1 - mu))
            return {"key": "value", "value": ent / len(d["set"])}
        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FuzzyLogicAnswer:
        return FuzzyLogicAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Membership values are interpreted in [0,1] unless explicitly transformed.",
                "Operator calculations use standard min/max/product/sum fuzzy norms.",
                "Defuzzification formulas assume discrete support points.",
            ],
            checks=["Primary numeric outputs are recomputed in verify()."],
            confidence=confidence,
            next_steps=["Ask for Sugeno inference, rule-base aggregation, linguistic variable design, or fuzzy-control tuning."],
        )

    def _coerce(self, problem: dict[str, Any]) -> FuzzyLogicProblem:
        if isinstance(problem, FuzzyLogicProblem):
            return problem
        return FuzzyLogicProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=problem.get("data", {}))

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return FuzzyLogicProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("fuzzy-logic", "fuzzy logic").split())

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
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{anchors[0]} must be in [0,1].")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        matches = list(re.finditer(rf"\b{re.escape(phrase)}\b", query))
        if not matches:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        idx = matches[-1].end()
        body = query[idx:]
        body = re.split(
            r"\s+a\s+|\s+b\s+|\s+c\s+|\s+d\s+|\s+mu\s+|\s+x\s+|\s+values\s+|\s+weights\s+|\s+set\s+|\s+alpha\s+|\s+matrix_a\s+|\s+matrix_b\s+|\s+ratio\s+",
            body,
            maxsplit=1,
        )[0]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_matrix_after(query: str, label: str) -> list[list[float]]:
        pattern = rf"\b{re.escape(label)}\b\s*(.*?)\s*(?=\bmatrix_a\b|\bmatrix_b\b|$)"
        match = re.search(pattern, query)
        if not match:
            raise ValueError(f"Could not extract matrix after label {label}.")
        body = match.group(1).strip()
        row_tokens = [row.strip() for row in body.split(";") if row.strip()]
        if not row_tokens:
            raise ValueError("Matrix must contain at least one row.")
        matrix = [[float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)] for row in row_tokens]
        if not matrix or any(len(row) == 0 for row in matrix):
            raise ValueError("Matrix rows must contain numeric values.")
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("All matrix rows must have the same length.")
        return matrix

    @staticmethod
    def _triangular_mu(x: float, a: float, b: float, c: float) -> float:
        if x <= a or x >= c:
            return 0.0
        if math.isclose(x, b, abs_tol=1e-12):
            return 1.0
        if x < b:
            return 0.0 if math.isclose(b, a, abs_tol=1e-12) else (x - a) / (b - a)
        return 0.0 if math.isclose(c, b, abs_tol=1e-12) else (c - x) / (c - b)

    @staticmethod
    def _trapezoidal_mu(x: float, a: float, b: float, c: float, d: float) -> float:
        if x <= a or x >= d:
            return 0.0
        if b <= x <= c:
            return 1.0
        if x < b:
            return 0.0 if math.isclose(b, a, abs_tol=1e-12) else (x - a) / (b - a)
        return 0.0 if math.isclose(d, c, abs_tol=1e-12) else (d - x) / (d - c)

    @staticmethod
    def _validate_same_length(a: list[float], b: list[float], name_a: str, name_b: str) -> None:
        if len(a) != len(b):
            raise ValueError(f"{name_a} and {name_b} must have equal length.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "fuzzy logic": "fuzzy_logic",
            "triangular": "triangular_membership",
            "trapezoidal": "trapezoidal_membership",
            "gaussian": "gaussian_membership",
            "defuzzification": "defuzzification",
            "mamdani": "mamdani",
            "alpha cut": "alpha_cut",
            "entropy": "fuzzy_entropy",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "fuzzy_logic"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[Any], expected: list[Any], tol: float = 1e-8) -> bool:
        if len(actual) != len(expected):
            return False
        for a, b in zip(actual, expected):
            if isinstance(a, list) and isinstance(b, list):
                if not cls._vector_close(a, b, tol):
                    return False
            elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not cls._close(float(a), float(b), tol):
                    return False
            else:
                if a != b:
                    return False
        return True

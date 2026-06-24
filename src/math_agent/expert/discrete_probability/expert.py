"""Discrete Probability Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DiscreteProbabilityProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DiscreteProbabilityAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


_VECTOR_STOP = (
    "values", "probs", "at", "target", "outcomes", "n", "k", "p", "a", "b",
    "intersection", "given", "prior", "likelihood", "evidence",
)


class DiscreteProbabilityExpert(ExpertModule):
    name = "discrete_probability"
    description = (
        "Discrete probability expert for finite/countable outcomes, PMFs, CDFs, "
        "conditional probability, independence, Bayes theorem, Bernoulli/binomial/"
        "geometric/discrete-uniform distributions, expected value, variance, "
        "normalization checks, and probability tables."
    )

    EPSILON = 1e-9

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define discrete probability",
            "complement probability p 0.3",
            "union probability a 0.4 b 0.5 intersection 0.2",
            "intersection independent a 0.4 b 0.5",
            "conditional probability intersection 0.2 given 0.5",
            "bayes prior 0.01 likelihood 0.95 evidence 0.05",
            "independence check intersection 0.2 a 0.4 b 0.5",
            "pmf normalize probs 0.2 0.3 0.5",
            "pmf expected values 1 2 3 probs 0.2 0.3 0.5",
            "pmf variance values 1 2 3 probs 0.2 0.3 0.5",
            "pmf cdf values 1 2 3 probs 0.2 0.3 0.5 at 2",
            "discrete uniform probability outcomes 6",
            "discrete uniform mean a 1 b 6",
            "discrete uniform variance a 1 b 6",
            "bernoulli mean p 0.7",
            "bernoulli variance p 0.7",
            "bernoulli pmf k 1 p 0.7",
            "binomial pmf n 10 k 3 p 0.4",
            "binomial mean n 10 p 0.4",
            "binomial variance n 10 p 0.4",
            "binomial cdf n 10 k 3 p 0.4",
            "geometric pmf k 3 p 0.2",
            "geometric mean p 0.2",
            "geometric variance p 0.2",
            "probability table outcomes heads tails probs 0.5 0.5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "discrete probability", "sample space", "pmf", "probability mass",
            "cdf", "complement probability", "union probability",
            "intersection independent", "conditional probability", "bayes",
            "independence check", "discrete uniform", "bernoulli", "binomial",
            "geometric", "probability table",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # most-specific phrases first
        if "complement probability" in q:
            return self._mk("complement_probability", raw, {"p": self._prob(q, ("p",))})
        if "union probability" in q:
            return self._mk("union_probability", raw, {
                "a": self._prob(q, ("a",)),
                "b": self._prob(q, ("b",)),
                "intersection": self._prob(q, ("intersection",)),
            })
        if "intersection independent" in q:
            return self._mk("independent_intersection", raw, {
                "a": self._prob(q, ("a",)),
                "b": self._prob(q, ("b",)),
            })
        if "conditional probability" in q:
            return self._mk("conditional_probability", raw, {
                "intersection": self._prob(q, ("intersection",)),
                "given": self._prob(q, ("given",)),
            })
        if "bayes" in q:
            return self._mk("bayes_theorem", raw, {
                "prior": self._prob(q, ("prior",)),
                "likelihood": self._prob(q, ("likelihood",)),
                "evidence": self._prob(q, ("evidence",)),
            })
        if "independence check" in q:
            return self._mk("independence_check", raw, {
                "intersection": self._prob(q, ("intersection",)),
                "a": self._prob(q, ("a",)),
                "b": self._prob(q, ("b",)),
            })
        if "pmf normalize" in q:
            return self._mk("pmf_normalization", raw, {"probs": self._vec(q, "probs")})
        if "pmf expected" in q:
            return self._mk("pmf_expected_value", raw, {
                "values": self._vec(q, "values"),
                "probs": self._vec(q, "probs"),
            })
        if "pmf variance" in q:
            return self._mk("pmf_variance", raw, {
                "values": self._vec(q, "values"),
                "probs": self._vec(q, "probs"),
            })
        if "pmf cdf" in q:
            return self._mk("pmf_cdf_at", raw, {
                "values": self._vec(q, "values"),
                "probs": self._vec(q, "probs"),
                "at": self._num(q, ("at", "x")),
            })
        if "discrete uniform probability" in q:
            return self._mk("discrete_uniform_probability", raw, {
                "outcomes": int(self._num(q, ("outcomes", "n"))),
            })
        if "discrete uniform mean" in q:
            return self._mk("discrete_uniform_mean", raw, {
                "a": int(self._num(q, ("a",))),
                "b": int(self._num(q, ("b",))),
            })
        if "discrete uniform variance" in q:
            return self._mk("discrete_uniform_variance", raw, {
                "a": int(self._num(q, ("a",))),
                "b": int(self._num(q, ("b",))),
            })
        if "bernoulli mean" in q:
            return self._mk("bernoulli_mean", raw, {"p": self._prob(q, ("p",))})
        if "bernoulli variance" in q:
            return self._mk("bernoulli_variance", raw, {"p": self._prob(q, ("p",))})
        if "bernoulli pmf" in q:
            return self._mk("bernoulli_pmf", raw, {
                "k": int(self._num(q, ("k",))),
                "p": self._prob(q, ("p",)),
            })
        if "binomial pmf" in q:
            return self._mk("binomial_pmf", raw, {
                "n": int(self._num(q, ("n",))),
                "k": int(self._num(q, ("k",))),
                "p": self._prob(q, ("p",)),
            })
        if "binomial mean" in q:
            return self._mk("binomial_mean", raw, {
                "n": int(self._num(q, ("n",))),
                "p": self._prob(q, ("p",)),
            })
        if "binomial variance" in q:
            return self._mk("binomial_variance", raw, {
                "n": int(self._num(q, ("n",))),
                "p": self._prob(q, ("p",)),
            })
        if "binomial cdf" in q:
            return self._mk("binomial_cdf", raw, {
                "n": int(self._num(q, ("n",))),
                "k": int(self._num(q, ("k",))),
                "p": self._prob(q, ("p",)),
            })
        if "geometric pmf" in q:
            return self._mk("geometric_pmf", raw, {
                "k": int(self._num(q, ("k",))),
                "p": self._prob(q, ("p",)),
            })
        if "geometric mean" in q:
            return self._mk("geometric_mean", raw, {"p": self._prob(q, ("p",))})
        if "geometric variance" in q:
            return self._mk("geometric_variance", raw, {"p": self._prob(q, ("p",))})
        if "probability table" in q:
            return self._mk("probability_table", raw, {
                "outcomes": self._items(q, "outcomes", stop_at=("probs",)),
                "probs": self._vec(q, "probs"),
            })
        if any(t in q for t in ("define", "what is", "explain")) or "discrete probability" in q:
            return self._mk("definition", raw, {"topic": self._topic(q)})

        raise ValueError("Could not parse discrete probability query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "complement_probability": self._solve_complement,
            "union_probability": self._solve_union,
            "independent_intersection": self._solve_independent_intersection,
            "conditional_probability": self._solve_conditional,
            "bayes_theorem": self._solve_bayes,
            "independence_check": self._solve_independence_check,
            "pmf_normalization": self._solve_pmf_normalization,
            "pmf_expected_value": self._solve_pmf_expected_value,
            "pmf_variance": self._solve_pmf_variance,
            "pmf_cdf_at": self._solve_pmf_cdf_at,
            "discrete_uniform_probability": self._solve_discrete_uniform_probability,
            "discrete_uniform_mean": self._solve_discrete_uniform_mean,
            "discrete_uniform_variance": self._solve_discrete_uniform_variance,
            "bernoulli_mean": self._solve_bernoulli_mean,
            "bernoulli_variance": self._solve_bernoulli_variance,
            "bernoulli_pmf": self._solve_bernoulli_pmf,
            "binomial_pmf": self._solve_binomial_pmf,
            "binomial_mean": self._solve_binomial_mean,
            "binomial_variance": self._solve_binomial_variance,
            "binomial_cdf": self._solve_binomial_cdf,
            "geometric_pmf": self._solve_geometric_pmf,
            "geometric_mean": self._solve_geometric_mean,
            "geometric_variance": self._solve_geometric_variance,
            "probability_table": self._solve_probability_table,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown discrete probability kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, DiscreteProbabilityAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            actual = answer.result[expected["key"]]
            value = expected["value"]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, DiscreteProbabilityAnswer):
            return f"Discrete probability result: {answer}"
        lines = [
            "Discrete Probability Expert Decision",
            "------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")
        lines.extend([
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
        ])
        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)
        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    # ----- solvers ------------------------------------------------------

    def _solve_definition(self, p):
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("discrete_probability", ""))
        return self._answer(topic, f"Defined {topic.replace('_',' ')}.", {"definition": definition}, 0.96), [Step("Retrieve definition", topic)]

    def _solve_complement(self, p):
        value = 1 - p.data["p"]
        return self._answer("complement_probability", "Computed complement probability.", {"probability": value}, 0.99), [Step("P(Ac)=1-P(A)", str(value))]

    def _solve_union(self, p):
        value = p.data["a"] + p.data["b"] - p.data["intersection"]
        return self._answer("union_probability", "Computed union probability.", {"probability": value}, 0.99), [Step("P(A or B)=P(A)+P(B)-P(A and B)", str(value))]

    def _solve_independent_intersection(self, p):
        value = p.data["a"] * p.data["b"]
        return self._answer("independent_intersection", "Computed independent intersection probability.", {"probability": value}, 0.99), [Step("P(A and B)=P(A)P(B)", str(value))]

    def _solve_conditional(self, p):
        if p.data["given"] <= 0:
            raise ValueError("Conditioning event must have positive probability.")
        value = p.data["intersection"] / p.data["given"]
        return self._answer("conditional_probability", "Computed conditional probability.", {"probability": value}, 0.99), [Step("P(A|B)=P(A and B)/P(B)", str(value))]

    def _solve_bayes(self, p):
        if p.data["evidence"] <= 0:
            raise ValueError("Evidence probability must be positive.")
        value = p.data["likelihood"] * p.data["prior"] / p.data["evidence"]
        return self._answer("bayes_theorem", "Applied Bayes theorem.", {"posterior": value}, 0.99), [Step("P(H|E)=P(E|H)P(H)/P(E)", str(value))]

    def _solve_independence_check(self, p):
        expected = p.data["a"] * p.data["b"]
        independent = self._close(p.data["intersection"], expected)
        return self._answer("independence_check", "Checked independence using product rule.", {"independent": independent, "expected_intersection": expected}, 0.99), [Step("Compare observed and expected intersection", str(independent))]

    def _solve_pmf_normalization(self, p):
        probs = p.data["probs"]
        valid = self._valid_prob_vector(probs)
        total = sum(probs)
        return self._answer("pmf_normalization", "Checked PMF normalization.", {"valid": valid, "sum": total}, 0.99), [Step("Probabilities nonnegative and sum to 1", str(valid))]

    def _solve_pmf_expected_value(self, p):
        values, probs = self._validated_pairs(p.data["values"], p.data["probs"])
        expected = sum(x * pr for x, pr in zip(values, probs))
        return self._answer("pmf_expected_value", "Computed expected value.", {"expected_value": expected}, 0.99), [Step("E[X]=sum x p(x)", str(expected))]

    def _solve_pmf_variance(self, p):
        values, probs = self._validated_pairs(p.data["values"], p.data["probs"])
        mean = sum(x * pr for x, pr in zip(values, probs))
        variance = sum(((x - mean) ** 2) * pr for x, pr in zip(values, probs))
        return self._answer("pmf_variance", "Computed variance.", {"mean": mean, "variance": variance}, 0.99), [Step("Var(X)=sum (x-mu)^2 p(x)", str(variance))]

    def _solve_pmf_cdf_at(self, p):
        values, probs = self._validated_pairs(p.data["values"], p.data["probs"])
        cdf = sum(pr for x, pr in zip(values, probs) if x <= p.data["at"])
        return self._answer("pmf_cdf_at", "Computed CDF at given x.", {"cdf": cdf}, 0.99), [Step("Sum PMF for x <= target", str(cdf))]

    def _solve_discrete_uniform_probability(self, p):
        if p.data["outcomes"] <= 0:
            raise ValueError("outcomes must be positive.")
        probability = 1 / p.data["outcomes"]
        return self._answer("discrete_uniform_probability", "Computed single-outcome probability.", {"probability": probability}, 0.99), [Step("1/n for n equally likely outcomes", str(probability))]

    def _solve_discrete_uniform_mean(self, p):
        a, b = self._validate_interval(p.data["a"], p.data["b"])
        mean = (a + b) / 2
        return self._answer("discrete_uniform_mean", "Computed mean of integer discrete uniform.", {"mean": mean}, 0.99), [Step("(a+b)/2", str(mean))]

    def _solve_discrete_uniform_variance(self, p):
        a, b = self._validate_interval(p.data["a"], p.data["b"])
        n = b - a + 1
        variance = (n * n - 1) / 12
        return self._answer("discrete_uniform_variance", "Computed variance of integer discrete uniform.", {"variance": variance}, 0.99), [Step("(n^2-1)/12", str(variance))]

    def _solve_bernoulli_mean(self, p):
        return self._answer("bernoulli_mean", "Computed Bernoulli mean.", {"mean": p.data["p"]}, 0.99), [Step("E[X]=p", str(p.data["p"]))]

    def _solve_bernoulli_variance(self, p):
        variance = p.data["p"] * (1 - p.data["p"])
        return self._answer("bernoulli_variance", "Computed Bernoulli variance.", {"variance": variance}, 0.99), [Step("p(1-p)", str(variance))]

    def _solve_bernoulli_pmf(self, p):
        k, prob = p.data["k"], p.data["p"]
        if k not in (0, 1):
            value = 0.0
        else:
            value = prob if k == 1 else 1 - prob
        return self._answer("bernoulli_pmf", "Computed Bernoulli PMF.", {"probability": value}, 0.99), [Step("P(X=1)=p, P(X=0)=1-p", str(value))]

    def _solve_binomial_pmf(self, p):
        n, k, prob = p.data["n"], p.data["k"], p.data["p"]
        value = 0.0 if k > n or k < 0 else math.comb(n, k) * (prob ** k) * ((1 - prob) ** (n - k))
        return self._answer("binomial_pmf", "Computed binomial PMF.", {"probability": value}, 0.99), [Step("C(n,k)p^k(1-p)^(n-k)", str(value))]

    def _solve_binomial_mean(self, p):
        mean = p.data["n"] * p.data["p"]
        return self._answer("binomial_mean", "Computed binomial mean.", {"mean": mean}, 0.99), [Step("E[X]=np", str(mean))]

    def _solve_binomial_variance(self, p):
        variance = p.data["n"] * p.data["p"] * (1 - p.data["p"])
        return self._answer("binomial_variance", "Computed binomial variance.", {"variance": variance}, 0.99), [Step("Var(X)=np(1-p)", str(variance))]

    def _solve_binomial_cdf(self, p):
        n, k, prob = p.data["n"], p.data["k"], p.data["p"]
        cdf = sum(math.comb(n, i) * (prob ** i) * ((1 - prob) ** (n - i)) for i in range(0, min(k, n) + 1))
        return self._answer("binomial_cdf", "Computed binomial CDF P(X<=k).", {"cdf": cdf}, 0.99), [Step("Sum PMF from 0 to k", str(cdf))]

    def _solve_geometric_pmf(self, p):
        prob, k = p.data["p"], p.data["k"]
        if k < 1:
            value = 0.0
        else:
            value = ((1 - prob) ** (k - 1)) * prob
        return self._answer("geometric_pmf", "Computed geometric PMF (trial count).", {"probability": value}, 0.99), [Step("(1-p)^(k-1)p", str(value))]

    def _solve_geometric_mean(self, p):
        prob = self._strict_positive_probability(p.data["p"], "p")
        mean = 1 / prob
        return self._answer("geometric_mean", "Computed geometric mean (trial count).", {"mean": mean}, 0.99), [Step("E[X]=1/p", str(mean))]

    def _solve_geometric_variance(self, p):
        prob = self._strict_positive_probability(p.data["p"], "p")
        variance = (1 - prob) / (prob * prob)
        return self._answer("geometric_variance", "Computed geometric variance.", {"variance": variance}, 0.99), [Step("(1-p)/p^2", str(variance))]

    def _solve_probability_table(self, p):
        outcomes, probs = p.data["outcomes"], p.data["probs"]
        if len(outcomes) != len(probs):
            raise ValueError("Outcomes and probabilities must have same length.")
        valid = self._valid_prob_vector(probs)
        table = [{"outcome": o, "probability": pr} for o, pr in zip(outcomes, probs)]
        return self._answer("probability_table", "Built probability table.", {"table": table, "valid": valid}, 0.99), [Step("Pair outcomes with probabilities", str(valid))]

    # ----- verification ------------------------------------------------

    def _expected_value(self, p: DiscreteProbabilityProblem):
        d = p.data
        if p.kind == "complement_probability":
            return {"key": "probability", "value": float(1 - d["p"])}
        if p.kind == "union_probability":
            return {"key": "probability", "value": float(d["a"] + d["b"] - d["intersection"])}
        if p.kind == "independent_intersection":
            return {"key": "probability", "value": float(d["a"] * d["b"])}
        if p.kind == "conditional_probability":
            return {"key": "probability", "value": float(d["intersection"] / d["given"])}
        if p.kind == "bayes_theorem":
            return {"key": "posterior", "value": float(d["likelihood"] * d["prior"] / d["evidence"])}
        if p.kind == "pmf_expected_value":
            return {"key": "expected_value", "value": float(sum(x * pr for x, pr in zip(d["values"], d["probs"])))}
        if p.kind == "binomial_mean":
            return {"key": "mean", "value": float(d["n"] * d["p"])}
        if p.kind == "binomial_variance":
            return {"key": "variance", "value": float(d["n"] * d["p"] * (1 - d["p"]))}
        if p.kind == "bernoulli_variance":
            return {"key": "variance", "value": float(d["p"] * (1 - d["p"]))}
        if p.kind == "geometric_mean":
            return {"key": "mean", "value": float(1 / d["p"])}
        if p.kind == "discrete_uniform_probability":
            return {"key": "probability", "value": float(1 / d["outcomes"])}
        return None

    # ----- helpers -----------------------------------------------------

    def _answer(self, topic, conclusion, result, confidence):
        return DiscreteProbabilityAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Probabilities are real numbers in [0,1].",
                "Discrete random variables have finite or countable outcome sets.",
                "PMFs must have nonnegative probabilities summing to 1.",
                "Geometric distribution uses trial-count convention: support k=1,2,3,...",
                "Binomial distribution counts successes in n independent Bernoulli trials.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for hypergeometric, negative binomial, Poisson, Markov chains, "
                "probability generating functions, Bayesian discrete models, or "
                "combinatorial probability."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DiscreteProbabilityProblem:
        if isinstance(problem, DiscreteProbabilityProblem):
            return problem
        return DiscreteProbabilityProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind, raw, data):
        return DiscreteProbabilityProblem(kind=kind, raw_query=raw, data=data).__dict__

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("discrete-probability", "discrete probability")
            .replace("probability-mass", "probability mass")
            .split()
        )

    @staticmethod
    def _valid_prob_vector(probs: list[float]) -> bool:
        return bool(probs) and all(pr >= 0 for pr in probs) and math.isclose(sum(probs), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    @classmethod
    def _validated_pairs(cls, values, probs):
        if len(values) != len(probs):
            raise ValueError("Values and probabilities must have same length.")
        if not cls._valid_prob_vector(probs):
            raise ValueError("Probabilities must be nonnegative and sum to 1.")
        return values, probs

    @staticmethod
    def _validate_interval(a: int, b: int) -> tuple[int, int]:
        if b < a:
            raise ValueError("Require b >= a.")
        return a, b

    @staticmethod
    def _strict_positive_probability(value: float, name: str) -> float:
        if value <= 0 or value > 1:
            raise ValueError(f"{name} must satisfy 0 < {name} <= 1.")
        return value

    @staticmethod
    def _num(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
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
    def _prob(cls, query: str, anchors: tuple[str, ...]) -> float:
        value = cls._num(query, anchors)
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return float(value)

    @staticmethod
    def _vec(query: str, phrase: str) -> list[float]:
        # Use last occurrence of " phrase " as anchor.
        anchor = f" {phrase} "
        padded = f" {query} "
        idx = padded.rfind(anchor)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = padded[idx + len(anchor):]
        split_re = r"\s(?:" + "|".join(re.escape(s) for s in _VECTOR_STOP) + r")\s"
        match = re.search(split_re, " " + body)
        if match:
            body = (" " + body)[: match.start()]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _items(query: str, phrase: str, stop_at: tuple[str, ...] = ()) -> list[str]:
        anchor = f" {phrase} "
        padded = f" {query} "
        idx = padded.rfind(anchor)
        if idx == -1:
            raise ValueError(f"Could not find item phrase: {phrase}")
        body = padded[idx + len(anchor):]
        if stop_at:
            split_re = r"\s(?:" + "|".join(re.escape(s) for s in stop_at) + r")\s"
            match = re.search(split_re, " " + body)
            if match:
                body = (" " + body)[: match.start()]
        items = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", body)
        if not items:
            raise ValueError(f"No items found after {phrase}.")
        return items

    @staticmethod
    def _topic(query: str) -> str:
        mapping = {
            "discrete probability": "discrete_probability",
            "sample space": "sample_space",
            "pmf": "probability_mass_function",
            "probability mass": "probability_mass_function",
            "cdf": "cumulative_distribution_function",
            "conditional": "conditional_probability",
            "independence": "independence",
            "bayes": "bayes_theorem",
            "bernoulli": "bernoulli_distribution",
            "binomial": "binomial_distribution",
            "geometric": "geometric_distribution",
            "uniform": "discrete_uniform_distribution",
            "expected": "expected_value",
            "variance": "variance",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "discrete_probability"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

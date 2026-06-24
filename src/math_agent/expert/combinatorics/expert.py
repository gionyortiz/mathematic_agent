"""Combinatorics Expert Agent.

Complete combinatorics reasoning subsystem.

Handles:
- factorials
- permutations
- combinations
- arrangements with repetition
- combinations with repetition
- binomial coefficients
- multinomial coefficients
- counting rule
- inclusion-exclusion
- pigeonhole principle
- derangements
- Catalan numbers
- Stirling numbers of the second kind
- integer partitions basics
- power set size
- subset counting
- recurrence-style counting basics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CombinatoricsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CombinatoricsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CombinatoricsExpert(ExpertModule):
    name = "combinatorics"
    description = (
        "Combinatorics expert for counting, factorials, permutations, combinations, "
        "binomial coefficients, multinomial coefficients, inclusion-exclusion, "
        "pigeonhole principle, derangements, Catalan numbers, Stirling numbers, "
        "integer partitions, power sets, and discrete counting structures."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "factorial n 5",
            "permutation n 5 r 3",
            "combination n 5 r 3",
            "arrangements with repetition n 10 r 4",
            "combinations with repetition n 5 r 3",
            "binomial coefficient n 10 k 4",
            "multinomial counts 2 3 1",
            "counting rule choices 3 4 5",
            "inclusion exclusion two A 20 B 30 intersection 5",
            "inclusion exclusion three A 20 B 30 C 40 AB 5 AC 6 BC 7 ABC 2",
            "pigeonhole items 10 boxes 3",
            "derangements n 5",
            "catalan n 4",
            "stirling second n 5 k 2",
            "integer partitions n 5",
            "power set size n 6",
            "subsets of size n 10 k 3",
            "define combinatorics",
            "define permutation",
            "define combination",
            "define pigeonhole principle",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "combinatorics",
            "counting",
            "factorial",
            "permutation",
            "combination",
            "arrangement",
            "with repetition",
            "binomial coefficient",
            "multinomial",
            "counting rule",
            "product rule",
            "sum rule",
            "inclusion exclusion",
            "inclusion-exclusion",
            "pigeonhole",
            "derangement",
            "catalan",
            "stirling",
            "integer partition",
            "partitions",
            "power set",
            "subset",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CombinatoricsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "factorial"):
            return CombinatoricsProblem(
                kind="factorial",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "permutation"):
            return CombinatoricsProblem(
                kind="permutation",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n",))),
                    "r": int(self._extract_number_after(q, ("r",))),
                },
            ).__dict__

        if self._mentions(q, "combinations with repetition"):
            return CombinatoricsProblem(
                kind="combinations_with_repetition",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n",))),
                    "r": int(self._extract_number_after(q, ("r", "k"))),
                },
            ).__dict__

        if self._mentions(q, "combination"):
            return CombinatoricsProblem(
                kind="combination",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n",))),
                    "r": int(self._extract_number_after(q, ("r", "k"))),
                },
            ).__dict__

        if self._mentions(q, "arrangements with repetition"):
            return CombinatoricsProblem(
                kind="arrangements_with_repetition",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n",))),
                    "r": int(self._extract_number_after(q, ("r",))),
                },
            ).__dict__

        if self._mentions(q, "binomial coefficient"):
            return CombinatoricsProblem(
                kind="binomial_coefficient",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n",))),
                    "k": int(self._extract_number_after(q, ("k", "r"))),
                },
            ).__dict__

        if self._mentions(q, "multinomial"):
            counts = [int(value) for value in self._extract_numbers(q)]
            return CombinatoricsProblem(
                kind="multinomial_coefficient",
                raw_query=raw,
                data={"counts": counts},
            ).__dict__

        if self._mentions(q, "counting rule", "product rule"):
            choices = [int(value) for value in self._extract_numbers(q)]
            return CombinatoricsProblem(
                kind="multiplication_rule",
                raw_query=raw,
                data={"choices": choices},
            ).__dict__

        if self._mentions(q, "inclusion exclusion three"):
            return CombinatoricsProblem(
                kind="inclusion_exclusion_three",
                raw_query=raw,
                data={
                    "A": self._extract_number_after(q, ("A", "a")),
                    "B": self._extract_number_after(q, ("B", "b")),
                    "C": self._extract_number_after(q, ("C", "c")),
                    "AB": self._extract_number_after(q, ("AB", "ab")),
                    "AC": self._extract_number_after(q, ("AC", "ac")),
                    "BC": self._extract_number_after(q, ("BC", "bc")),
                    "ABC": self._extract_number_after(q, ("ABC", "abc")),
                },
            ).__dict__

        if self._mentions(q, "inclusion exclusion two", "inclusion exclusion"):
            return CombinatoricsProblem(
                kind="inclusion_exclusion_two",
                raw_query=raw,
                data={
                    "A": self._extract_number_after(q, ("A", "a")),
                    "B": self._extract_number_after(q, ("B", "b")),
                    "intersection": self._extract_number_after(q, ("intersection", "AB", "ab")),
                },
            ).__dict__

        if self._mentions(q, "pigeonhole"):
            return CombinatoricsProblem(
                kind="pigeonhole_minimum_box",
                raw_query=raw,
                data={
                    "items": int(self._extract_number_after(q, ("items", "objects", "pigeons"))),
                    "boxes": int(self._extract_number_after(q, ("boxes", "holes"))),
                },
            ).__dict__

        if self._mentions(q, "derangement"):
            return CombinatoricsProblem(
                kind="derangements",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "catalan"):
            return CombinatoricsProblem(
                kind="catalan_number",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "stirling second", "stirling number"):
            return CombinatoricsProblem(
                kind="stirling_second",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n",))),
                    "k": int(self._extract_number_after(q, ("k",))),
                },
            ).__dict__

        if self._mentions(q, "integer partitions", "partitions"):
            return CombinatoricsProblem(
                kind="integer_partitions",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "power set size"):
            return CombinatoricsProblem(
                kind="power_set_size",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=self._last_number(q)))},
            ).__dict__

        if self._mentions(q, "subsets of size"):
            return CombinatoricsProblem(
                kind="subsets_of_size",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n",))),
                    "k": int(self._extract_number_after(q, ("k", "size"))),
                },
            ).__dict__

        raise ValueError("Could not parse combinatorics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "factorial": self._solve_factorial,
            "permutation": self._solve_permutation,
            "combination": self._solve_combination,
            "arrangements_with_repetition": self._solve_arrangements_with_repetition,
            "combinations_with_repetition": self._solve_combinations_with_repetition,
            "binomial_coefficient": self._solve_binomial_coefficient,
            "multinomial_coefficient": self._solve_multinomial,
            "multiplication_rule": self._solve_multiplication_rule,
            "inclusion_exclusion_two": self._solve_inclusion_exclusion_two,
            "inclusion_exclusion_three": self._solve_inclusion_exclusion_three,
            "pigeonhole_minimum_box": self._solve_pigeonhole,
            "derangements": self._solve_derangements,
            "catalan_number": self._solve_catalan,
            "stirling_second": self._solve_stirling_second,
            "integer_partitions": self._solve_integer_partitions,
            "power_set_size": self._solve_power_set_size,
            "subsets_of_size": self._solve_subsets_of_size,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown combinatorics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CombinatoricsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = self._close(actual, value) if isinstance(value, float) else actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CombinatoricsAnswer):
            return f"Combinatorics result: {answer}"

        lines = [
            "Combinatorics Expert Decision",
            "-----------------------------",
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

    def _solve_definition(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("combinatorics"))

        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_factorial(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        value = math.factorial(n)

        answer = self._answer("factorial", "Computed n factorial.", {"n": n, "factorial": value}, 0.99)
        return answer, [Step("Apply n! product", f"{n}! = {value}")]

    def _solve_permutation(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        r = self._nonnegative_int(p.data["r"], "r")
        self._require_r_le_n(r, n)
        value = math.factorial(n) // math.factorial(n - r)

        answer = self._answer(
            "permutation",
            "Computed ordered selection without replacement.",
            {"n": n, "r": r, "permutations": value},
            0.99,
        )
        return answer, [Step("Use P(n,r)=n!/(n-r)!", str(value))]

    def _solve_combination(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        r = self._nonnegative_int(p.data["r"], "r")
        self._require_r_le_n(r, n)
        value = math.comb(n, r)

        answer = self._answer(
            "combination",
            "Computed unordered selection without replacement.",
            {"n": n, "r": r, "combinations": value},
            0.99,
        )
        return answer, [Step("Use C(n,r)=n!/(r!(n-r)!)", str(value))]

    def _solve_arrangements_with_repetition(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        r = self._nonnegative_int(p.data["r"], "r")
        value = n**r

        answer = self._answer(
            "arrangements_with_repetition",
            "Computed ordered selections with repetition allowed.",
            {"n": n, "r": r, "arrangements": value},
            0.99,
        )
        return answer, [Step("Use n^r", str(value))]

    def _solve_combinations_with_repetition(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._positive_int(p.data["n"], "n")
        r = self._nonnegative_int(p.data["r"], "r")
        value = math.comb(n + r - 1, r)

        answer = self._answer(
            "combinations_with_repetition",
            "Computed unordered selections with repetition using stars and bars.",
            {"n": n, "r": r, "combinations_with_repetition": value},
            0.99,
        )
        return answer, [Step("Use C(n+r-1,r)", str(value))]

    def _solve_binomial_coefficient(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        k = self._nonnegative_int(p.data["k"], "k")
        self._require_r_le_n(k, n)
        value = math.comb(n, k)

        answer = self._answer(
            "binomial_coefficient",
            "Computed binomial coefficient.",
            {"n": n, "k": k, "binomial_coefficient": value},
            0.99,
        )
        return answer, [Step("Use n choose k", str(value))]

    def _solve_multinomial(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        counts = [self._nonnegative_int(value, "count") for value in p.data["counts"]]
        if not counts:
            raise ValueError("Multinomial coefficient requires counts.")

        total = sum(counts)
        denominator = math.prod(math.factorial(count) for count in counts)
        value = math.factorial(total) // denominator

        answer = self._answer(
            "multinomial_coefficient",
            "Computed multinomial coefficient.",
            {"counts": counts, "total": total, "multinomial_coefficient": value},
            0.99,
        )
        return answer, [Step("Use n!/(k1!k2!...km!)", str(value))]

    def _solve_multiplication_rule(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        choices = [self._nonnegative_int(value, "choice count") for value in p.data["choices"]]
        if not choices:
            raise ValueError("Counting rule requires at least one choice count.")

        value = math.prod(choices)

        answer = self._answer(
            "multiplication_rule",
            "Computed total outcomes using the multiplication rule.",
            {"choices": choices, "total_outcomes": value},
            0.99,
        )
        return answer, [Step("Multiply independent choice counts", str(value))]

    def _solve_inclusion_exclusion_two(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        a = p.data["A"]
        b = p.data["B"]
        intersection = p.data["intersection"]
        union = a + b - intersection

        answer = self._answer(
            "inclusion_exclusion_two",
            "Computed union size for two sets.",
            {"A": a, "B": b, "intersection": intersection, "union": union},
            0.99,
        )
        return answer, [Step("Use |A union B|=|A|+|B|-|A intersection B|", str(union))]

    def _solve_inclusion_exclusion_three(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        d = p.data
        union = d["A"] + d["B"] + d["C"] - d["AB"] - d["AC"] - d["BC"] + d["ABC"]

        answer = self._answer(
            "inclusion_exclusion_three",
            "Computed union size for three sets.",
            {**d, "union": union},
            0.99,
        )
        return answer, [Step("Use 3-set inclusion-exclusion", str(union))]

    def _solve_pigeonhole(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        items = self._nonnegative_int(p.data["items"], "items")
        boxes = self._positive_int(p.data["boxes"], "boxes")
        minimum_max_box = math.ceil(items / boxes)

        answer = self._answer(
            "pigeonhole_principle",
            "Computed guaranteed minimum maximum occupancy.",
            {"items": items, "boxes": boxes, "minimum_max_box": minimum_max_box},
            0.99,
        )
        return answer, [Step("Use ceil(items/boxes)", str(minimum_max_box))]

    def _solve_derangements(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        value = self._derangement(n)

        answer = self._answer(
            "derangements",
            "Computed number of permutations with no fixed points.",
            {"n": n, "derangements": value},
            0.99,
        )
        return answer, [Step("Use derangement recurrence", str(value))]

    def _solve_catalan(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        value = math.comb(2 * n, n) // (n + 1)

        answer = self._answer(
            "catalan_number",
            "Computed Catalan number.",
            {"n": n, "catalan": value},
            0.99,
        )
        return answer, [Step("Use C_n=(1/(n+1))*binom(2n,n)", str(value))]

    def _solve_stirling_second(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        k = self._nonnegative_int(p.data["k"], "k")
        value = self._stirling_second(n, k)

        answer = self._answer(
            "stirling_second_kind",
            "Computed Stirling number of the second kind.",
            {"n": n, "k": k, "stirling_second": value},
            0.99,
        )
        return answer, [Step("Use recurrence S(n,k)=kS(n-1,k)+S(n-1,k-1)", str(value))]

    def _solve_integer_partitions(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        value = self._partition_number(n)

        answer = self._answer(
            "integer_partitions",
            "Computed number of integer partitions of n.",
            {"n": n, "partitions": value},
            0.98,
        )
        return answer, [Step("Use dynamic programming partition count", str(value))]

    def _solve_power_set_size(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        value = 2**n

        answer = self._answer(
            "power_set_size",
            "Computed number of subsets in a power set.",
            {"n": n, "power_set_size": value},
            0.99,
        )
        return answer, [Step("Use 2^n subsets", str(value))]

    def _solve_subsets_of_size(self, p: CombinatoricsProblem) -> tuple[CombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        k = self._nonnegative_int(p.data["k"], "k")
        self._require_r_le_n(k, n)
        value = math.comb(n, k)

        answer = self._answer(
            "subsets_of_size",
            "Computed number of k-element subsets.",
            {"n": n, "k": k, "subsets": value},
            0.99,
        )
        return answer, [Step("Use C(n,k)", str(value))]

    def _expected_value(self, p: CombinatoricsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "factorial":
            return {"key": "factorial", "value": math.factorial(d["n"])}

        if p.kind == "permutation":
            return {"key": "permutations", "value": math.factorial(d["n"]) // math.factorial(d["n"] - d["r"])}

        if p.kind == "combination":
            return {"key": "combinations", "value": math.comb(d["n"], d["r"])}

        if p.kind == "arrangements_with_repetition":
            return {"key": "arrangements", "value": d["n"] ** d["r"]}

        if p.kind == "combinations_with_repetition":
            return {"key": "combinations_with_repetition", "value": math.comb(d["n"] + d["r"] - 1, d["r"])}

        if p.kind == "binomial_coefficient":
            return {"key": "binomial_coefficient", "value": math.comb(d["n"], d["k"])}

        if p.kind == "multinomial_coefficient":
            total = sum(d["counts"])
            value = math.factorial(total) // math.prod(math.factorial(count) for count in d["counts"])
            return {"key": "multinomial_coefficient", "value": value}

        if p.kind == "multiplication_rule":
            return {"key": "total_outcomes", "value": math.prod(d["choices"])}

        if p.kind == "inclusion_exclusion_two":
            return {"key": "union", "value": d["A"] + d["B"] - d["intersection"]}

        if p.kind == "inclusion_exclusion_three":
            return {"key": "union", "value": d["A"] + d["B"] + d["C"] - d["AB"] - d["AC"] - d["BC"] + d["ABC"]}

        if p.kind == "pigeonhole_minimum_box":
            return {"key": "minimum_max_box", "value": math.ceil(d["items"] / d["boxes"])}

        if p.kind == "derangements":
            return {"key": "derangements", "value": self._derangement(d["n"])}

        if p.kind == "catalan_number":
            return {"key": "catalan", "value": math.comb(2 * d["n"], d["n"]) // (d["n"] + 1)}

        if p.kind == "stirling_second":
            return {"key": "stirling_second", "value": self._stirling_second(d["n"], d["k"])}

        if p.kind == "integer_partitions":
            return {"key": "partitions", "value": self._partition_number(d["n"])}

        if p.kind == "power_set_size":
            return {"key": "power_set_size", "value": 2 ** d["n"]}

        if p.kind == "subsets_of_size":
            return {"key": "subsets", "value": math.comb(d["n"], d["k"])}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CombinatoricsAnswer:
        return CombinatoricsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Objects are discrete and finite unless stated otherwise.",
                "Selections are interpreted exactly according to ordered/unordered and replacement/no-replacement wording.",
                "All counts are exact integer counts.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for generating functions, recurrence derivations, graph counting, or asymptotic counting."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CombinatoricsProblem:
        if isinstance(problem, CombinatoricsProblem):
            return problem
        return CombinatoricsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _derangement(n: int) -> int:
        if n == 0:
            return 1
        if n == 1:
            return 0

        prev2 = 1
        prev1 = 0

        for k in range(2, n + 1):
            current = (k - 1) * (prev1 + prev2)
            prev2, prev1 = prev1, current

        return prev1

    @staticmethod
    def _stirling_second(n: int, k: int) -> int:
        if k > n:
            return 0

        dp = [[0] * (k + 1) for _ in range(n + 1)]
        dp[0][0] = 1

        for i in range(1, n + 1):
            for j in range(1, min(i, k) + 1):
                dp[i][j] = j * dp[i - 1][j] + dp[i - 1][j - 1]

        return dp[n][k]

    @staticmethod
    def _partition_number(n: int) -> int:
        dp = [0] * (n + 1)
        dp[0] = 1

        for part in range(1, n + 1):
            for total in range(part, n + 1):
                dp[total] += dp[total - part]

        return dp[n]

    @staticmethod
    def _nonnegative_int(value: int | float, name: str) -> int:
        value = int(value)
        if value < 0:
            raise ValueError(f"{name} must be nonnegative.")
        return value

    @staticmethod
    def _positive_int(value: int | float, name: str) -> int:
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    @staticmethod
    def _require_r_le_n(r: int, n: int) -> None:
        if r > n:
            raise ValueError("r/k cannot be greater than n.")

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("inclusion-exclusion", "inclusion exclusion")
            .replace("power-set", "power set")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", query)]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "combinatorics": "combinatorics",
            "counting": "counting",
            "factorial": "factorial",
            "permutation": "permutation",
            "combination": "combination",
            "binomial": "binomial_coefficient",
            "multinomial": "multinomial_coefficient",
            "inclusion exclusion": "inclusion_exclusion",
            "pigeonhole": "pigeonhole_principle",
            "derangement": "derangement",
            "catalan": "catalan_number",
            "stirling": "stirling_numbers",
            "partition": "integer_partitions",
            "power set": "power_set",
            "subset": "subset_counting",
            "product rule": "multiplication_rule",
            "sum rule": "addition_rule",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "combinatorics"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

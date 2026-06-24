"""Enumerative Combinatorics Expert Agent.

Complete enumerative-combinatorics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class EnumerativeCombinatoricsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class EnumerativeCombinatoricsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class EnumerativeCombinatoricsExpert(ExpertModule):
    name = "enumerative_combinatorics"
    description = (
        "Enumerative combinatorics expert for exact counting: factorials, permutations, "
        "combinations, multisets, multinomials, integer compositions, partitions, derangements, "
        "inclusion-exclusion, Stirling numbers, Bell numbers, Catalan numbers, binomial coefficients, "
        "and basic generating-function coefficient logic."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define enumerative combinatorics",
            "factorial n 5",
            "permutation n 5 r 2",
            "combination n 5 r 2",
            "combination repetition n 4 r 3",
            "circular permutation n 5",
            "multinomial counts 2 3 1",
            "composition count n 7 k 3",
            "weak composition count n 7 k 3",
            "partition number n 6",
            "derangement n 5",
            "inclusion exclusion two a 10 b 8 intersection 3",
            "inclusion exclusion three a 10 b 8 c 7 ab 3 ac 2 bc 1 abc 1",
            "stirling second n 5 k 2",
            "bell number n 5",
            "catalan n 4",
            "pascal n 5 k 2",
            "binomial coefficient n 6 k 3",
            "binomial theorem coefficient n 5 k 2",
            "generating coefficient geometric n 4",
            "generating coefficient one_over_one_minus_x_power k 3 n 5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "enumerative combinatorics",
            "factorial",
            "permutation",
            "combination",
            "combination repetition",
            "circular permutation",
            "multinomial",
            "composition count",
            "weak composition",
            "partition number",
            "derangement",
            "inclusion exclusion",
            "stirling second",
            "bell number",
            "catalan",
            "pascal",
            "binomial coefficient",
            "binomial theorem coefficient",
            "generating coefficient",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "combination repetition"):
            return self._mk(
                "combination_with_repetition",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "r": int(self._extract_nonnegative_number_after(q, ("r",))),
                },
            )
        if self._mentions(q, "circular permutation"):
            return self._mk(
                "circular_permutation",
                raw,
                {"n": int(self._extract_positive_number_after(q, ("n",)))},
            )
        if self._mentions(q, "weak composition count"):
            return self._mk(
                "weak_composition_count",
                raw,
                {
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "k": int(self._extract_positive_number_after(q, ("k",))),
                },
            )
        if self._mentions(q, "composition count"):
            return self._mk(
                "composition_count",
                raw,
                {
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                    "k": int(self._extract_positive_number_after(q, ("k",))),
                },
            )
        if self._mentions(q, "inclusion exclusion three"):
            return self._mk(
                "inclusion_exclusion_three",
                raw,
                {
                    "a": int(self._extract_nonnegative_number_after(q, ("a",))),
                    "b": int(self._extract_nonnegative_number_after(q, ("b",))),
                    "c": int(self._extract_nonnegative_number_after(q, ("c",))),
                    "ab": int(self._extract_nonnegative_number_after(q, ("ab",))),
                    "ac": int(self._extract_nonnegative_number_after(q, ("ac",))),
                    "bc": int(self._extract_nonnegative_number_after(q, ("bc",))),
                    "abc": int(self._extract_nonnegative_number_after(q, ("abc",))),
                },
            )
        if self._mentions(q, "inclusion exclusion two"):
            return self._mk(
                "inclusion_exclusion_two",
                raw,
                {
                    "a": int(self._extract_nonnegative_number_after(q, ("a",))),
                    "b": int(self._extract_nonnegative_number_after(q, ("b",))),
                    "intersection": int(self._extract_nonnegative_number_after(q, ("intersection", "ab"))),
                },
            )
        if self._mentions(q, "stirling second"):
            return self._mk(
                "stirling_second",
                raw,
                {
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "k": int(self._extract_nonnegative_number_after(q, ("k",))),
                },
            )
        if self._mentions(q, "bell number"):
            return self._mk(
                "bell_number",
                raw,
                {"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            )
        if self._mentions(q, "binomial theorem coefficient", "binomial coefficient"):
            return self._mk(
                "binomial_coefficient",
                raw,
                {
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "k": int(self._extract_nonnegative_number_after(q, ("k",))),
                },
            )
        if self._mentions(q, "generating coefficient one_over_one_minus_x_power"):
            return self._mk(
                "generating_coefficient_power",
                raw,
                {
                    "k": int(self._extract_positive_number_after(q, ("k",))),
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                },
            )
        if self._mentions(q, "generating coefficient geometric"):
            return self._mk(
                "generating_coefficient_geometric",
                raw,
                {"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            )
        if self._mentions(q, "factorial"):
            return self._mk(
                "factorial",
                raw,
                {"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            )
        if self._mentions(q, "permutation"):
            return self._mk(
                "permutation",
                raw,
                {
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "r": int(self._extract_nonnegative_number_after(q, ("r",))),
                },
            )
        if self._mentions(q, "combination"):
            return self._mk(
                "combination",
                raw,
                {
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "r": int(self._extract_nonnegative_number_after(q, ("r",))),
                },
            )
        if self._mentions(q, "multinomial"):
            return self._mk(
                "multinomial",
                raw,
                {"counts": self._extract_int_vector_after(q, "counts")},
            )
        if self._mentions(q, "partition number"):
            return self._mk(
                "partition_number",
                raw,
                {"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            )
        if self._mentions(q, "derangement"):
            return self._mk(
                "derangement",
                raw,
                {"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            )
        if self._mentions(q, "catalan"):
            return self._mk(
                "catalan_number",
                raw,
                {"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            )
        if self._mentions(q, "pascal"):
            return self._mk(
                "pascal_entry",
                raw,
                {
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                    "k": int(self._extract_nonnegative_number_after(q, ("k",))),
                },
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse enumerative combinatorics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "factorial": self._solve_factorial,
            "permutation": self._solve_permutation,
            "combination": self._solve_combination,
            "combination_with_repetition": self._solve_combination_with_repetition,
            "circular_permutation": self._solve_circular_permutation,
            "multinomial": self._solve_multinomial,
            "composition_count": self._solve_composition_count,
            "weak_composition_count": self._solve_weak_composition_count,
            "partition_number": self._solve_partition_number,
            "derangement": self._solve_derangement,
            "inclusion_exclusion_two": self._solve_inclusion_exclusion_two,
            "inclusion_exclusion_three": self._solve_inclusion_exclusion_three,
            "stirling_second": self._solve_stirling_second,
            "bell_number": self._solve_bell_number,
            "catalan_number": self._solve_catalan_number,
            "pascal_entry": self._solve_pascal_entry,
            "binomial_coefficient": self._solve_binomial_coefficient,
            "generating_coefficient_geometric": self._solve_generating_coefficient_geometric,
            "generating_coefficient_power": self._solve_generating_coefficient_power,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown enumerative combinatorics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, EnumerativeCombinatoricsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            if expected is None:
                return True, answer.confidence
            ok = answer.result[expected["key"]] == expected["value"]
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, EnumerativeCombinatoricsAnswer):
            return f"Enumerative combinatorics result: {answer}"

        lines = [
            "Enumerative Combinatorics Expert Decision",
            "-----------------------------------------",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("enumerative_combinatorics"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_factorial(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        value = math.factorial(p.data["n"])
        return self._answer("factorial", "Computed factorial.", {"value": value}, 0.99), [Step("Use n!", str(value))]

    def _solve_permutation(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        n, r = p.data["n"], p.data["r"]
        value = 0 if r > n else math.factorial(n) // math.factorial(n - r)
        return self._answer("permutation", "Computed ordered selections nPr.", {"value": value}, 0.99), [Step("Use n!/(n-r)!", str(value))]

    def _solve_combination(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        n, r = p.data["n"], p.data["r"]
        value = 0 if r > n else math.comb(n, r)
        return self._answer("combination", "Computed unordered selections nCr.", {"value": value}, 0.99), [Step("Use n choose r", str(value))]

    def _solve_combination_with_repetition(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        n, r = p.data["n"], p.data["r"]
        value = math.comb(n + r - 1, r)
        return self._answer("combination_with_repetition", "Computed multiset combinations.", {"value": value}, 0.99), [Step("Use C(n+r-1,r)", str(value))]

    def _solve_circular_permutation(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        value = math.factorial(p.data["n"] - 1)
        return self._answer("circular_permutation", "Computed circular permutations up to rotation.", {"value": value}, 0.99), [Step("Use (n-1)!", str(value))]

    def _solve_multinomial(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        counts = p.data["counts"]
        if any(count < 0 for count in counts):
            raise ValueError("Multinomial counts must be nonnegative.")
        total = sum(counts)
        value = math.factorial(total)
        for count in counts:
            value //= math.factorial(count)
        return self._answer("multinomial", "Computed multinomial coefficient.", {"value": value}, 0.99), [Step("Use n!/(k1!k2!...km!)", str(value))]

    def _solve_composition_count(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        n, k = p.data["n"], p.data["k"]
        value = 0 if k > n else math.comb(n - 1, k - 1)
        return self._answer("composition_count", "Computed positive integer composition count.", {"value": value}, 0.99), [Step("Use C(n-1,k-1)", str(value))]

    def _solve_weak_composition_count(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        n, k = p.data["n"], p.data["k"]
        value = math.comb(n + k - 1, k - 1)
        return self._answer("weak_composition_count", "Computed weak composition count.", {"value": value}, 0.99), [Step("Use C(n+k-1,k-1)", str(value))]

    def _solve_partition_number(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        value = self._partition_number(p.data["n"])
        return self._answer("partition_number", "Computed integer partition number p(n).", {"value": value}, 0.98), [Step("Use partition DP recurrence by allowed parts", str(value))]

    def _solve_derangement(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        value = self._derangement(p.data["n"])
        return self._answer("derangement", "Computed derangement number !n.", {"value": value}, 0.99), [Step("Use !n=(n-1)(!(n-1)+!(n-2))", str(value))]

    def _solve_inclusion_exclusion_two(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        value = p.data["a"] + p.data["b"] - p.data["intersection"]
        return self._answer("inclusion_exclusion_two", "Computed two-set union size.", {"value": value}, 0.99), [Step("|A union B|=|A|+|B|-|A intersection B|", str(value))]

    def _solve_inclusion_exclusion_three(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        d = p.data
        value = d["a"] + d["b"] + d["c"] - d["ab"] - d["ac"] - d["bc"] + d["abc"]
        return self._answer("inclusion_exclusion_three", "Computed three-set union size.", {"value": value}, 0.99), [Step("Apply 3-set inclusion-exclusion", str(value))]

    def _solve_stirling_second(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        value = self._stirling_second(p.data["n"], p.data["k"])
        return self._answer("stirling_second", "Computed Stirling number of the second kind.", {"value": value}, 0.99), [Step("Use S(n,k)=kS(n-1,k)+S(n-1,k-1)", str(value))]

    def _solve_bell_number(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        value = sum(self._stirling_second(p.data["n"], k) for k in range(p.data["n"] + 1))
        return self._answer("bell_number", "Computed Bell number.", {"value": value}, 0.99), [Step("Use B(n)=sum S(n,k)", str(value))]

    def _solve_catalan_number(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        n = p.data["n"]
        value = math.comb(2 * n, n) // (n + 1)
        return self._answer("catalan_number", "Computed Catalan number.", {"value": value}, 0.99), [Step("Use C_n=(1/(n+1))C(2n,n)", str(value))]

    def _solve_pascal_entry(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        n, k = p.data["n"], p.data["k"]
        value = 0 if k > n else math.comb(n, k)
        return self._answer("pascal_entry", "Computed Pascal triangle entry.", {"value": value}, 0.99), [Step("Pascal entry equals binomial coefficient C(n,k)", str(value))]

    def _solve_binomial_coefficient(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        n, k = p.data["n"], p.data["k"]
        value = 0 if k > n else math.comb(n, k)
        return self._answer("binomial_coefficient", "Computed binomial coefficient.", {"value": value}, 0.99), [Step("Use C(n,k)", str(value))]

    def _solve_generating_coefficient_geometric(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        return self._answer("generating_coefficient_geometric", "Coefficient of x^n in 1/(1-x).", {"value": 1}, 0.99), [Step("[x^n] 1/(1-x)=1", "1")]

    def _solve_generating_coefficient_power(self, p: EnumerativeCombinatoricsProblem) -> tuple[EnumerativeCombinatoricsAnswer, list[Step]]:
        k, n = p.data["k"], p.data["n"]
        value = math.comb(n + k - 1, k - 1)
        return self._answer("generating_coefficient_power", "Coefficient of x^n in 1/(1-x)^k.", {"value": value}, 0.99), [Step("[x^n](1-x)^(-k)=C(n+k-1,k-1)", str(value))]

    def _expected_value(self, p: EnumerativeCombinatoricsProblem) -> dict[str, Any] | None:
        d = p.data
        if p.kind == "definition":
            return None
        if p.kind == "factorial":
            return {"key": "value", "value": math.factorial(d["n"])}
        if p.kind == "permutation":
            return {"key": "value", "value": 0 if d["r"] > d["n"] else math.factorial(d["n"]) // math.factorial(d["n"] - d["r"])}
        if p.kind == "combination":
            return {"key": "value", "value": 0 if d["r"] > d["n"] else math.comb(d["n"], d["r"])}
        if p.kind == "combination_with_repetition":
            return {"key": "value", "value": math.comb(d["n"] + d["r"] - 1, d["r"])}
        if p.kind == "circular_permutation":
            return {"key": "value", "value": math.factorial(d["n"] - 1)}
        if p.kind == "multinomial":
            total = sum(d["counts"])
            value = math.factorial(total)
            for count in d["counts"]:
                value //= math.factorial(count)
            return {"key": "value", "value": value}
        if p.kind == "composition_count":
            return {"key": "value", "value": 0 if d["k"] > d["n"] else math.comb(d["n"] - 1, d["k"] - 1)}
        if p.kind == "weak_composition_count":
            return {"key": "value", "value": math.comb(d["n"] + d["k"] - 1, d["k"] - 1)}
        if p.kind == "partition_number":
            return {"key": "value", "value": self._partition_number(d["n"])}
        if p.kind == "derangement":
            return {"key": "value", "value": self._derangement(d["n"])}
        if p.kind == "inclusion_exclusion_two":
            return {"key": "value", "value": d["a"] + d["b"] - d["intersection"]}
        if p.kind == "inclusion_exclusion_three":
            return {"key": "value", "value": d["a"] + d["b"] + d["c"] - d["ab"] - d["ac"] - d["bc"] + d["abc"]}
        if p.kind == "stirling_second":
            return {"key": "value", "value": self._stirling_second(d["n"], d["k"])}
        if p.kind == "bell_number":
            return {"key": "value", "value": sum(self._stirling_second(d["n"], k) for k in range(d["n"] + 1))}
        if p.kind == "catalan_number":
            return {"key": "value", "value": math.comb(2 * d["n"], d["n"]) // (d["n"] + 1)}
        if p.kind == "pascal_entry":
            return {"key": "value", "value": 0 if d["k"] > d["n"] else math.comb(d["n"], d["k"])}
        if p.kind == "binomial_coefficient":
            return {"key": "value", "value": 0 if d["k"] > d["n"] else math.comb(d["n"], d["k"])}
        if p.kind == "generating_coefficient_geometric":
            return {"key": "value", "value": 1}
        if p.kind == "generating_coefficient_power":
            return {"key": "value", "value": math.comb(d["n"] + d["k"] - 1, d["k"] - 1)}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> EnumerativeCombinatoricsAnswer:
        return EnumerativeCombinatoricsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Inputs are interpreted as nonnegative integers unless stated otherwise.",
                "Permutation means ordered selection without replacement.",
                "Combination means unordered selection without replacement.",
                "Combination with repetition means multiset selection.",
                "Composition count uses ordered positive parts.",
                "Weak composition count uses ordered nonnegative parts.",
                "Partition number counts unordered positive integer partitions.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for recurrence derivations, generating functions, q-series, Polya counting, Burnside lemma, integer partitions with restrictions, or asymptotic enumeration."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> EnumerativeCombinatoricsProblem:
        if isinstance(problem, EnumerativeCombinatoricsProblem):
            return problem
        return EnumerativeCombinatoricsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return EnumerativeCombinatoricsProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    @staticmethod
    def _partition_number(n: int) -> int:
        if n < 0:
            raise ValueError("n must be nonnegative.")
        dp = [0] * (n + 1)
        dp[0] = 1
        for part in range(1, n + 1):
            for total in range(part, n + 1):
                dp[total] += dp[total - part]
        return dp[n]

    @staticmethod
    def _derangement(n: int) -> int:
        if n < 0:
            raise ValueError("n must be nonnegative.")
        if n == 0:
            return 1
        if n == 1:
            return 0
        previous_two, previous_one = 1, 0
        for i in range(2, n + 1):
            previous_two, previous_one = previous_one, (i - 1) * (previous_two + previous_one)
        return previous_one

    @staticmethod
    def _stirling_second(n: int, k: int) -> int:
        if n < 0 or k < 0:
            raise ValueError("n and k must be nonnegative.")
        if k > n:
            return 0
        dp = [[0] * (k + 1) for _ in range(n + 1)]
        dp[0][0] = 1
        for i in range(1, n + 1):
            for j in range(1, min(i, k) + 1):
                dp[i][j] = j * dp[i - 1][j] + dp[i - 1][j - 1]
        return dp[n][k]

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("enumerative-combinatorics", "enumerative combinatorics")
            .replace("inclusion-exclusion", "inclusion exclusion")
            .replace("one over one minus x power", "one_over_one_minus_x_power")
            .split()
        )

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
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _extract_int_vector_after(query: str, phrase: str) -> list[int]:
        match = re.search(rf"\b{re.escape(phrase)}\b", query)
        if not match:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = query[match.end():]
        values = [int(item) for item in re.findall(r"-?\d+", body)]
        if not values:
            raise ValueError(f"No integer vector found after {phrase}.")
        return values

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "enumerative combinatorics": "enumerative_combinatorics",
            "factorial": "factorial",
            "permutation": "permutations",
            "combination": "combinations",
            "repetition": "combinations_with_repetition",
            "circular": "circular_permutations",
            "multinomial": "multinomial_coefficients",
            "composition": "integer_compositions",
            "partition": "integer_partitions",
            "derangement": "derangements",
            "inclusion exclusion": "inclusion_exclusion",
            "stirling": "stirling_numbers",
            "bell": "bell_numbers",
            "catalan": "catalan_numbers",
            "generating": "generating_functions",
            "binomial": "binomial_coefficients",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "enumerative_combinatorics"
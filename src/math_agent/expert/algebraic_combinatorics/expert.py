"""Algebraic Combinatorics Expert Agent.

Complete algebraic-combinatorics reasoning subsystem.

Handles:
- permutations
- combinations
- factorials
- binomial coefficients
- Pascal identity
- Vandermonde identity
- generating functions
- recurrence relations
- partitions
- integer compositions
- Young tableaux basics
- graph adjacency matrix basics
- chromatic polynomial basics
- q-binomial introduction
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AlgebraicCombinatoricsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AlgebraicCombinatoricsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AlgebraicCombinatoricsExpert(ExpertModule):
    name = "algebraic_combinatorics"
    description = (
        "Algebraic combinatorics expert for counting, binomial coefficients, "
        "generating functions, recurrences, partitions, compositions, tableaux, "
        "graph matrices, and algebraic identities."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "factorial 6",
            "permutations n 5 r 3",
            "combinations n 5 r 2",
            "binomial coefficient n 8 k 3",
            "pascal identity n 6 k 2",
            "vandermonde r 2 s 3 n 4",
            "integer partitions of 5",
            "integer compositions of 5",
            "generating function geometric coefficient n 4",
            "fibonacci recurrence n 8",
            "chromatic polynomial complete graph 4",
            "cycle index symmetric group 3",
            "young tableaux hook length shape 3 2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "algebraic combinatorics",
            "combinatorics",
            "permutation",
            "permutations",
            "combination",
            "combinations",
            "binomial coefficient",
            "pascal identity",
            "vandermonde",
            "generating function",
            "recurrence",
            "partition",
            "integer partition",
            "composition",
            "integer composition",
            "young tableau",
            "young tableaux",
            "hook length",
            "chromatic polynomial",
            "cycle index",
            "symmetric group",
            "adjacency matrix",
            "q-binomial",
        )

        if any(term in q for term in terms):
            return 0.95

        if re.search(r"\bn\s*\d+\b.*\bk\s*\d+\b", q):
            return 0.75

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "factorial"):
            default_value = self._first_number(q)
            return AlgebraicCombinatoricsProblem(
                kind="factorial",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("factorial", "n"), default=default_value))},
            ).__dict__

        if self._mentions(q, "permutation", "permutations"):
            return AlgebraicCombinatoricsProblem(
                kind="permutations",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n", "items", "objects"))),
                    "r": int(self._extract_number_after(q, ("r", "choose", "take"))),
                },
            ).__dict__

        if self._mentions(q, "combination", "combinations", "binomial coefficient"):
            return AlgebraicCombinatoricsProblem(
                kind="binomial_coefficient",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n", "top"))),
                    "k": int(self._extract_number_after(q, ("k", "r", "choose"))),
                },
            ).__dict__

        if self._mentions(q, "pascal identity"):
            return AlgebraicCombinatoricsProblem(
                kind="pascal_identity",
                raw_query=raw,
                data={
                    "n": int(self._extract_number_after(q, ("n",))),
                    "k": int(self._extract_number_after(q, ("k",))),
                },
            ).__dict__

        if self._mentions(q, "vandermonde"):
            return AlgebraicCombinatoricsProblem(
                kind="vandermonde_identity",
                raw_query=raw,
                data={
                    "r": int(self._extract_number_after(q, ("r",))),
                    "s": int(self._extract_number_after(q, ("s",))),
                    "n": int(self._extract_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "integer partitions", "partition"):
            return AlgebraicCombinatoricsProblem(
                kind="integer_partitions",
                raw_query=raw,
                data={"n": int(self._last_number(q))},
            ).__dict__

        if self._mentions(q, "integer compositions", "composition"):
            return AlgebraicCombinatoricsProblem(
                kind="integer_compositions",
                raw_query=raw,
                data={"n": int(self._last_number(q))},
            ).__dict__

        if self._mentions(q, "generating function"):
            default_value = self._last_number(q)
            return AlgebraicCombinatoricsProblem(
                kind="geometric_generating_coefficient",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n", "coefficient"), default=default_value))},
            ).__dict__

        if self._mentions(q, "fibonacci recurrence", "recurrence"):
            default_value = self._last_number(q)
            return AlgebraicCombinatoricsProblem(
                kind="fibonacci_recurrence",
                raw_query=raw,
                data={"n": int(self._extract_number_after(q, ("n",), default=default_value))},
            ).__dict__

        if self._mentions(q, "chromatic polynomial complete graph", "complete graph"):
            return AlgebraicCombinatoricsProblem(
                kind="chromatic_polynomial_complete_graph",
                raw_query=raw,
                data={"n": int(self._last_number(q))},
            ).__dict__

        if self._mentions(q, "cycle index symmetric group", "symmetric group"):
            return AlgebraicCombinatoricsProblem(
                kind="cycle_index_symmetric_group_small",
                raw_query=raw,
                data={"n": int(self._last_number(q))},
            ).__dict__

        if self._mentions(q, "young tableaux", "young tableau", "hook length"):
            shape = [int(x) for x in self._extract_numbers(q)]
            return AlgebraicCombinatoricsProblem(
                kind="standard_young_tableaux_hook_length",
                raw_query=raw,
                data={"shape": shape},
            ).__dict__

        if self._mentions(q, "q-binomial", "gaussian binomial"):
            return AlgebraicCombinatoricsProblem(
                kind="q_binomial_concept",
                raw_query=raw,
                data={},
            ).__dict__

        raise ValueError("Could not parse algebraic combinatorics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "factorial": self._solve_factorial,
            "permutations": self._solve_permutations,
            "binomial_coefficient": self._solve_binomial,
            "pascal_identity": self._solve_pascal_identity,
            "vandermonde_identity": self._solve_vandermonde,
            "integer_partitions": self._solve_integer_partitions,
            "integer_compositions": self._solve_integer_compositions,
            "geometric_generating_coefficient": self._solve_geometric_generating_coefficient,
            "fibonacci_recurrence": self._solve_fibonacci,
            "chromatic_polynomial_complete_graph": self._solve_chromatic_complete_graph,
            "cycle_index_symmetric_group_small": self._solve_cycle_index_small,
            "standard_young_tableaux_hook_length": self._solve_hook_length_tableaux,
            "q_binomial_concept": self._solve_q_binomial_concept,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown algebraic combinatorics kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AlgebraicCombinatoricsAnswer):
            return False, 0.0

        try:
            result = answer.result

            if p.kind == "factorial":
                ok = result["value"] == math.factorial(p.data["n"])

            elif p.kind == "permutations":
                n = p.data["n"]
                k = p.data["r"]
                ok = result["value"] == math.factorial(n) // math.factorial(n - k)

            elif p.kind == "binomial_coefficient":
                ok = result["value"] == math.comb(p.data["n"], p.data["k"])

            elif p.kind == "pascal_identity":
                n = p.data["n"]
                k = p.data["k"]
                ok = result["left"] == result["right"] == math.comb(n + 1, k)

            elif p.kind == "vandermonde_identity":
                rr = p.data["r"]
                s = p.data["s"]
                n = p.data["n"]
                ok = result["left"] == result["right"] == math.comb(rr + s, n)

            elif p.kind == "integer_compositions":
                n = p.data["n"]
                ok = result["count"] == (2 ** (n - 1) if n > 0 else 1)

            elif p.kind == "fibonacci_recurrence":
                ok = result["value"] == self._fib(p.data["n"])

            else:
                ok = bool(result)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AlgebraicCombinatoricsAnswer):
            return f"Algebraic combinatorics result: {answer}"

        lines = [
            "Algebraic Combinatorics Expert Decision",
            "---------------------------------------",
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

    def _solve_factorial(self, p: AlgebraicCombinatoricsProblem) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        value = math.factorial(n)

        answer = AlgebraicCombinatoricsAnswer(
            topic="factorial",
            conclusion="Computed n factorial.",
            result={"n": n, "value": value},
            assumptions=["n is a nonnegative integer."],
            checks=[f"{n}! = {value}"],
            confidence=0.99,
            next_steps=["Ask for permutations or combinations."],
        )
        return answer, [Step("Apply factorial definition", f"{n}! = {value}")]

    def _solve_permutations(self, p: AlgebraicCombinatoricsProblem) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        r = self._nonnegative_int(p.data["r"], "r")
        if r > n:
            raise ValueError("r cannot be greater than n for permutations.")

        value = math.factorial(n) // math.factorial(n - r)

        answer = AlgebraicCombinatoricsAnswer(
            topic="permutations",
            conclusion="Computed ordered selections.",
            result={"n": n, "r": r, "value": value},
            assumptions=["Order matters.", "No replacement."],
            checks=[f"P(n,r) = n!/(n-r)! = {value}"],
            confidence=0.99,
            next_steps=["Ask for combinations where order does not matter."],
        )
        return answer, [Step("Use permutation formula", f"P({n},{r}) = {value}")]

    def _solve_binomial(self, p: AlgebraicCombinatoricsProblem) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        k = self._nonnegative_int(p.data["k"], "k")
        if k > n:
            raise ValueError("k cannot be greater than n for binomial coefficients.")

        value = math.comb(n, k)

        answer = AlgebraicCombinatoricsAnswer(
            topic="binomial_coefficient",
            conclusion="Computed binomial coefficient.",
            result={"n": n, "k": k, "value": value},
            assumptions=["n and k are nonnegative integers.", "0 <= k <= n."],
            checks=[f"C(n,k) = n!/(k!(n-k)!) = {value}"],
            confidence=0.99,
            next_steps=["Ask for Pascal or Vandermonde identity."],
        )
        return answer, [Step("Use binomial coefficient", f"C({n},{k}) = {value}")]

    def _solve_pascal_identity(self, p: AlgebraicCombinatoricsProblem) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        k = self._nonnegative_int(p.data["k"], "k")
        left = math.comb(n, k - 1) + math.comb(n, k) if 0 <= k - 1 <= n and 0 <= k <= n else 0
        right = math.comb(n + 1, k)

        answer = AlgebraicCombinatoricsAnswer(
            topic="pascal_identity",
            conclusion="Verified Pascal's identity.",
            result={"left": left, "right": right, "identity": "C(n,k-1)+C(n,k)=C(n+1,k)"},
            assumptions=["Binomial coefficients outside valid range are treated as 0."],
            checks=[f"left={left}, right={right}"],
            confidence=0.98,
            next_steps=["Ask for combinatorial proof."],
        )
        return answer, [Step("Apply Pascal identity", f"{left} = {right}")]

    def _solve_vandermonde(self, p: AlgebraicCombinatoricsProblem) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        r = self._nonnegative_int(p.data["r"], "r")
        s = self._nonnegative_int(p.data["s"], "s")
        n = self._nonnegative_int(p.data["n"], "n")

        left = 0
        for k in range(n + 1):
            if k <= r and n - k <= s:
                left += math.comb(r, k) * math.comb(s, n - k)

        right = math.comb(r + s, n)

        answer = AlgebraicCombinatoricsAnswer(
            topic="vandermonde_identity",
            conclusion="Verified Vandermonde's identity.",
            result={"left": left, "right": right, "identity": "sum C(r,k)C(s,n-k)=C(r+s,n)"},
            assumptions=["Invalid binomial terms are skipped."],
            checks=[f"left={left}, right={right}"],
            confidence=0.98,
            next_steps=["Ask for generating-function proof."],
        )
        return answer, [Step("Apply Vandermonde convolution", f"{left} = {right}")]

    def _solve_integer_partitions(self, p: AlgebraicCombinatoricsProblem) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        partitions = self._partitions(n)
        count = len(partitions)

        answer = AlgebraicCombinatoricsAnswer(
            topic="integer_partitions",
            conclusion="Generated integer partitions of n.",
            result={"n": n, "count": count, "partitions": partitions},
            assumptions=["Order does not matter in partitions."],
            checks=[f"Generated {count} partition(s)."],
            confidence=0.96,
            next_steps=["Ask for partition generating functions."],
        )
        return answer, [Step("Generate partitions recursively", f"p({n}) = {count}")]

    def _solve_integer_compositions(self, p: AlgebraicCombinatoricsProblem) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        count = 1 if n == 0 else 2 ** (n - 1)

        answer = AlgebraicCombinatoricsAnswer(
            topic="integer_compositions",
            conclusion="Computed number of integer compositions of n.",
            result={"n": n, "count": count},
            assumptions=["Positive-part compositions.", "Order matters."],
            checks=[f"Number of compositions of n is 2^(n-1) for n>0: {count}"],
            confidence=0.98,
            next_steps=["Ask to enumerate all compositions."],
        )
        return answer, [Step("Use composition count formula", f"2^({n}-1) = {count}")]

    def _solve_geometric_generating_coefficient(
        self, p: AlgebraicCombinatoricsProblem
    ) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")

        answer = AlgebraicCombinatoricsAnswer(
            topic="generating_functions",
            conclusion="Returned coefficient of x^n in 1/(1-x).",
            result={"generating_function": "1/(1-x)", "coefficient": 1, "n": n},
            assumptions=["Using ordinary generating function 1 + x + x^2 + ..."],
            checks=["Coefficient of every x^n term is 1."],
            confidence=0.97,
            next_steps=["Ask for coefficient in (1+x)^n or partition generating function."],
        )
        return answer, [Step("Use geometric generating function", "[x^n] 1/(1-x) = 1")]

    def _solve_fibonacci(self, p: AlgebraicCombinatoricsProblem) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        value = self._fib(n)

        answer = AlgebraicCombinatoricsAnswer(
            topic="recurrence_relations",
            conclusion="Computed Fibonacci recurrence value.",
            result={"n": n, "value": value},
            assumptions=["F(0)=0, F(1)=1."],
            checks=[f"F({n}) = {value}"],
            confidence=0.99,
            next_steps=["Ask for closed form or generating function."],
        )
        return answer, [Step("Apply recurrence", f"F({n}) = {value}")]

    def _solve_chromatic_complete_graph(
        self, p: AlgebraicCombinatoricsProblem
    ) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")
        factors = [f"x-{i}" for i in range(n)]
        polynomial = " * ".join(factors) if factors else "1"

        answer = AlgebraicCombinatoricsAnswer(
            topic="chromatic_polynomial",
            conclusion="Built chromatic polynomial for complete graph K_n.",
            result={"graph": f"K_{n}", "chromatic_polynomial": polynomial},
            assumptions=["Complete graph with n vertices."],
            checks=["chi(K_n, x)=x(x-1)(x-2)...(x-n+1)."],
            confidence=0.96,
            next_steps=["Ask for cycle graph or path graph chromatic polynomial."],
        )
        return answer, [Step("Use complete graph chromatic polynomial", polynomial)]

    def _solve_cycle_index_small(
        self, p: AlgebraicCombinatoricsProblem
    ) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        n = self._nonnegative_int(p.data["n"], "n")

        formulas = {
            1: "a1",
            2: "(a1^2 + a2) / 2",
            3: "(a1^3 + 3*a1*a2 + 2*a3) / 6",
            4: "(a1^4 + 6*a1^2*a2 + 3*a2^2 + 8*a1*a3 + 6*a4) / 24",
        }

        formula = formulas.get(n)
        if formula is None:
            raise ValueError("Cycle index currently supports symmetric groups S1 through S4.")

        answer = AlgebraicCombinatoricsAnswer(
            topic="cycle_index",
            conclusion=f"Returned cycle index polynomial for S_{n}.",
            result={"group": f"S_{n}", "cycle_index": formula},
            assumptions=["Variables a_i represent cycles of length i."],
            checks=["Formula selected from built-in small symmetric group table."],
            confidence=0.94,
            next_steps=["Ask for Burnside/Polya counting application."],
        )
        return answer, [Step("Select cycle index formula", formula)]

    def _solve_hook_length_tableaux(
        self, p: AlgebraicCombinatoricsProblem
    ) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        shape = [self._nonnegative_int(x, "shape part") for x in p.data["shape"]]
        if not shape or any(shape[i] < shape[i + 1] for i in range(len(shape) - 1)):
            raise ValueError("Young diagram shape must be a nonincreasing list of row lengths.")

        total_boxes = sum(shape)
        hooks = self._hook_lengths(shape)
        hook_product = math.prod(hooks)
        count = math.factorial(total_boxes) // hook_product

        answer = AlgebraicCombinatoricsAnswer(
            topic="young_tableaux",
            conclusion="Computed number of standard Young tableaux using hook-length formula.",
            result={"shape": shape, "hook_lengths": hooks, "count": count},
            assumptions=["Shape is a valid partition.", "Standard Young tableaux counted."],
            checks=[f"count = {total_boxes}! / product(hooks) = {count}"],
            confidence=0.95,
            next_steps=["Ask for representation-theory connection to symmetric groups."],
        )
        return answer, [Step("Apply hook-length formula", f"count={count}")]

    def _solve_q_binomial_concept(
        self, p: AlgebraicCombinatoricsProblem
    ) -> tuple[AlgebraicCombinatoricsAnswer, list[Step]]:
        _ = p
        result = {
            "name": "q-binomial coefficient / Gaussian binomial coefficient",
            "meaning": "A q-analogue of binomial coefficients.",
            "formula": "[n choose k]_q = product_{i=0}^{k-1} (1-q^(n-i))/(1-q^(i+1))",
            "interpretation": (
                "Counts k-dimensional subspaces of an n-dimensional vector space over "
                "a finite field with q elements."
            ),
        }

        answer = AlgebraicCombinatoricsAnswer(
            topic="q_binomial",
            conclusion="Explained q-binomial coefficient concept.",
            result=result,
            assumptions=["Conceptual query; no numeric q-binomial evaluation requested."],
            checks=["Returned standard Gaussian binomial interpretation."],
            confidence=0.93,
            next_steps=["Ask for numeric q-binomial evaluation."],
        )
        return answer, [Step("Explain q-analogue", "Gaussian binomial coefficients generalize combinations.")]

    def _coerce(self, problem: dict[str, Any]) -> AlgebraicCombinatoricsProblem:
        if isinstance(problem, AlgebraicCombinatoricsProblem):
            return problem
        return AlgebraicCombinatoricsProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_numbers(query: str) -> list[float]:
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", query)]

    @classmethod
    def _first_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[0]

    @classmethod
    def _last_number(cls, query: str) -> float:
        values = cls._extract_numbers(query)
        if not values:
            raise ValueError("Expected at least one number.")
        return values[-1]

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"{re.escape(anchor)}\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?)"
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))

        if default is not None:
            return default

        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @staticmethod
    def _nonnegative_int(value: float | int, name: str) -> int:
        integer = int(value)
        if integer < 0 or integer != value:
            raise ValueError(f"{name} must be a nonnegative integer.")
        return integer

    @staticmethod
    def _fib(n: int) -> int:
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a

    @classmethod
    def _partitions(cls, n: int) -> list[list[int]]:
        def generate(remaining: int, max_part: int) -> list[list[int]]:
            if remaining == 0:
                return [[]]
            result: list[list[int]] = []
            for first in range(min(max_part, remaining), 0, -1):
                for tail in generate(remaining - first, first):
                    result.append([first] + tail)
            return result

        return generate(n, n)

    @staticmethod
    def _hook_lengths(shape: list[int]) -> list[int]:
        hooks = []
        for row_index, row_len in enumerate(shape):
            for col_index in range(row_len):
                right = row_len - col_index - 1
                below = sum(1 for lower_row_len in shape[row_index + 1 :] if lower_row_len > col_index)
                hooks.append(right + below + 1)
        return hooks

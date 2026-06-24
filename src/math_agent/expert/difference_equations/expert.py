"""Difference Equations Expert Agent.

Complete difference-equations reasoning subsystem.

Handles:
- arithmetic sequences
- geometric sequences
- first-order linear difference equations
- affine recurrence x[n+1]=a*x[n]+b
- fixed points
- stability checks
- explicit solutions
- recurrence simulation
- Fibonacci recurrence
- second-order linear recurrence basics
- logistic map iteration
- discrete exponential growth
- discrete decay
- equilibrium analysis
- cobweb-style dynamics concepts
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class DifferenceEquationsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class DifferenceEquationsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class DifferenceEquationsExpert(ExpertModule):
    name = "difference_equations"
    description = (
        "Difference equations expert for discrete-time recurrences, arithmetic and geometric "
        "sequences, affine linear recurrences, fixed points, stability, Fibonacci recurrences, "
        "second-order linear recurrences, logistic maps, discrete growth, and discrete decay."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define difference equations",
            "define recurrence relation",
            "arithmetic sequence a0 2 d 3 n 5",
            "geometric sequence a0 2 r 3 n 5",
            "simulate affine a 0.5 b 2 x0 10 steps 5",
            "affine fixed point a 0.5 b 2",
            "affine stability a 0.5",
            "affine explicit a 0.5 b 2 x0 10 n 5",
            "linear homogeneous a 2 x0 3 n 4",
            "discrete growth x0 100 rate 0.1 n 5",
            "discrete decay x0 100 rate 0.1 n 5",
            "fibonacci n 10",
            "fibonacci sequence n 8",
            "second order step c1 1 c2 1 x0 0 x1 1 steps 8",
            "logistic map r 3.2 x0 0.2 steps 10",
            "logistic fixed points r 3.2",
            "logistic stability r 2.5",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "difference equations",
            "difference equation",
            "recurrence relation",
            "recurrence",
            "arithmetic sequence",
            "geometric sequence",
            "simulate affine",
            "affine fixed point",
            "affine stability",
            "affine explicit",
            "linear homogeneous",
            "discrete growth",
            "discrete decay",
            "fibonacci",
            "second order step",
            "logistic map",
            "logistic fixed points",
            "logistic stability",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return DifferenceEquationsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "arithmetic sequence"):
            return DifferenceEquationsProblem(
                kind="arithmetic_sequence",
                raw_query=raw,
                data={
                    "a0": self._extract_number_after(q, ("a0",)),
                    "d": self._extract_number_after(q, ("d", "difference")),
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "geometric sequence"):
            return DifferenceEquationsProblem(
                kind="geometric_sequence",
                raw_query=raw,
                data={
                    "a0": self._extract_number_after(q, ("a0",)),
                    "r": self._extract_number_after(q, ("r", "ratio")),
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "simulate affine"):
            return DifferenceEquationsProblem(
                kind="simulate_affine",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                },
            ).__dict__

        if self._mentions(q, "affine fixed point"):
            return DifferenceEquationsProblem(
                kind="affine_fixed_point",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            ).__dict__

        if self._mentions(q, "affine stability"):
            return DifferenceEquationsProblem(
                kind="affine_stability",
                raw_query=raw,
                data={"a": self._extract_number_after(q, ("a",))},
            ).__dict__

        if self._mentions(q, "affine explicit"):
            return DifferenceEquationsProblem(
                kind="affine_explicit_solution",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "linear homogeneous"):
            return DifferenceEquationsProblem(
                kind="linear_homogeneous",
                raw_query=raw,
                data={
                    "a": self._extract_number_after(q, ("a",)),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "discrete growth"):
            return DifferenceEquationsProblem(
                kind="discrete_growth",
                raw_query=raw,
                data={
                    "x0": self._extract_number_after(q, ("x0",)),
                    "rate": self._extract_number_after(q, ("rate",)),
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "discrete decay"):
            return DifferenceEquationsProblem(
                kind="discrete_decay",
                raw_query=raw,
                data={
                    "x0": self._extract_number_after(q, ("x0",)),
                    "rate": self._extract_number_after(q, ("rate",)),
                    "n": int(self._extract_nonnegative_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "fibonacci sequence"):
            return DifferenceEquationsProblem(
                kind="fibonacci_sequence",
                raw_query=raw,
                data={"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "fibonacci"):
            return DifferenceEquationsProblem(
                kind="fibonacci_number",
                raw_query=raw,
                data={"n": int(self._extract_nonnegative_number_after(q, ("n",)))},
            ).__dict__

        if self._mentions(q, "second order step"):
            return DifferenceEquationsProblem(
                kind="second_order_recurrence",
                raw_query=raw,
                data={
                    "c1": self._extract_number_after(q, ("c1",)),
                    "c2": self._extract_number_after(q, ("c2",)),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "x1": self._extract_number_after(q, ("x1",)),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                },
            ).__dict__

        if self._mentions(q, "logistic fixed points"):
            return DifferenceEquationsProblem(
                kind="logistic_fixed_points",
                raw_query=raw,
                data={"r": self._extract_number_after(q, ("r",))},
            ).__dict__

        if self._mentions(q, "logistic stability"):
            return DifferenceEquationsProblem(
                kind="logistic_stability",
                raw_query=raw,
                data={"r": self._extract_number_after(q, ("r",))},
            ).__dict__

        if self._mentions(q, "logistic map"):
            return DifferenceEquationsProblem(
                kind="logistic_map",
                raw_query=raw,
                data={
                    "r": self._extract_number_after(q, ("r",)),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                },
            ).__dict__

        raise ValueError("Could not parse difference equations query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "arithmetic_sequence": self._solve_arithmetic_sequence,
            "geometric_sequence": self._solve_geometric_sequence,
            "simulate_affine": self._solve_simulate_affine,
            "affine_fixed_point": self._solve_affine_fixed_point,
            "affine_stability": self._solve_affine_stability,
            "affine_explicit_solution": self._solve_affine_explicit_solution,
            "linear_homogeneous": self._solve_linear_homogeneous,
            "discrete_growth": self._solve_discrete_growth,
            "discrete_decay": self._solve_discrete_decay,
            "fibonacci_number": self._solve_fibonacci_number,
            "fibonacci_sequence": self._solve_fibonacci_sequence,
            "second_order_recurrence": self._solve_second_order_recurrence,
            "logistic_map": self._solve_logistic_map,
            "logistic_fixed_points": self._solve_logistic_fixed_points,
            "logistic_stability": self._solve_logistic_stability,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown difference equations kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, DifferenceEquationsAnswer):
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
        if not isinstance(answer, DifferenceEquationsAnswer):
            return f"Difference equations result: {answer}"

        lines = [
            "Difference Equations Expert Decision",
            "------------------------------------",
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

    def _solve_definition(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("difference_equations"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_arithmetic_sequence(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        value = p.data["a0"] + p.data["n"] * p.data["d"]
        answer = self._answer("arithmetic_sequence", "Computed nth arithmetic-sequence term.", {"x_n": value}, 0.99)
        return answer, [Step("Use x_n=a0+n*d", str(value))]

    def _solve_geometric_sequence(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        value = p.data["a0"] * (p.data["r"] ** p.data["n"])
        answer = self._answer("geometric_sequence", "Computed nth geometric-sequence term.", {"x_n": value}, 0.99)
        return answer, [Step("Use x_n=a0*r^n", str(value))]

    def _solve_simulate_affine(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        sequence = [p.data["x0"]]
        x = p.data["x0"]

        for _ in range(p.data["steps"]):
            x = p.data["a"] * x + p.data["b"]
            sequence.append(x)

        answer = self._answer(
            "simulate_affine",
            "Simulated affine recurrence x[n+1]=a*x[n]+b.",
            {"sequence": sequence, "final": sequence[-1]},
            0.99,
        )
        return answer, [Step("Iterate affine recurrence", str(sequence))]

    def _solve_affine_fixed_point(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]

        if math.isclose(1 - a, 0.0, rel_tol=self.EPSILON, abs_tol=self.EPSILON):
            fixed_point: Any = "none or infinitely many depending on b"
            if math.isclose(b, 0.0, rel_tol=self.EPSILON, abs_tol=self.EPSILON):
                fixed_point = "every real number"
        else:
            fixed_point = b / (1 - a)

        answer = self._answer(
            "affine_fixed_point",
            "Computed fixed point of x[n+1]=a*x[n]+b.",
            {"fixed_point": fixed_point},
            0.98,
        )
        return answer, [Step("Solve x=a*x+b", str(fixed_point))]

    def _solve_affine_stability(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        a = p.data["a"]
        stable = abs(a) < 1
        if stable:
            classification = "asymptotically stable"
        elif math.isclose(abs(a), 1.0, rel_tol=self.EPSILON, abs_tol=self.EPSILON):
            classification = "marginally stable or neutral"
        else:
            classification = "unstable"

        answer = self._answer(
            "affine_stability",
            "Classified stability for affine recurrence fixed point.",
            {"stable": stable, "classification": classification},
            0.99,
        )
        return answer, [Step("Check |a| relative to 1", f"|a|={abs(a)}")]

    def _solve_affine_explicit_solution(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        a = p.data["a"]
        b = p.data["b"]
        x0 = p.data["x0"]
        n = p.data["n"]

        if math.isclose(a, 1.0, rel_tol=self.EPSILON, abs_tol=self.EPSILON):
            x_n = x0 + n * b
        else:
            x_n = (a**n) * x0 + b * (1 - a**n) / (1 - a)

        answer = self._answer(
            "affine_explicit_solution",
            "Computed explicit solution for x[n+1]=a*x[n]+b.",
            {"x_n": x_n},
            0.99,
        )
        return answer, [Step("Use closed-form affine recurrence solution", str(x_n))]

    def _solve_linear_homogeneous(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        value = p.data["x0"] * (p.data["a"] ** p.data["n"])
        answer = self._answer(
            "linear_homogeneous",
            "Computed homogeneous first-order recurrence x[n]=a^n*x0.",
            {"x_n": value},
            0.99,
        )
        return answer, [Step("Use x_n=a^n*x0", str(value))]

    def _solve_discrete_growth(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        value = p.data["x0"] * ((1 + p.data["rate"]) ** p.data["n"])
        answer = self._answer(
            "discrete_growth",
            "Computed discrete exponential growth.",
            {"x_n": value},
            0.99,
        )
        return answer, [Step("Use x_n=x0*(1+r)^n", str(value))]

    def _solve_discrete_decay(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        value = p.data["x0"] * ((1 - p.data["rate"]) ** p.data["n"])
        answer = self._answer(
            "discrete_decay",
            "Computed discrete exponential decay.",
            {"x_n": value},
            0.99,
        )
        return answer, [Step("Use x_n=x0*(1-r)^n", str(value))]

    def _solve_fibonacci_number(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        value = self._fibonacci(p.data["n"])
        answer = self._answer("fibonacci_number", "Computed Fibonacci number.", {"fibonacci": value}, 0.99)
        return answer, [Step("Iterate F[n]=F[n-1]+F[n-2]", str(value))]

    def _solve_fibonacci_sequence(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        sequence = [self._fibonacci(i) for i in range(p.data["n"] + 1)]
        answer = self._answer(
            "fibonacci_sequence",
            "Computed Fibonacci sequence from F0 through Fn.",
            {"sequence": sequence},
            0.99,
        )
        return answer, [Step("Iterate Fibonacci recurrence", str(sequence))]

    def _solve_second_order_recurrence(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        sequence = [p.data["x0"], p.data["x1"]]

        for _ in range(2, p.data["steps"] + 1):
            sequence.append(p.data["c1"] * sequence[-1] + p.data["c2"] * sequence[-2])

        answer = self._answer(
            "second_order_recurrence",
            "Simulated second-order linear recurrence x[n]=c1*x[n-1]+c2*x[n-2].",
            {"sequence": sequence, "final": sequence[-1]},
            0.99,
        )
        return answer, [Step("Iterate second-order recurrence", str(sequence))]

    def _solve_logistic_map(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        r = p.data["r"]
        x = p.data["x0"]
        sequence = [x]

        for _ in range(p.data["steps"]):
            x = r * x * (1 - x)
            sequence.append(x)

        answer = self._answer(
            "logistic_map",
            "Iterated logistic map x[n+1]=r*x[n]*(1-x[n]).",
            {"sequence": sequence, "final": sequence[-1]},
            0.98,
        )
        return answer, [Step("Iterate logistic recurrence", str(sequence))]

    def _solve_logistic_fixed_points(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        r = p.data["r"]
        fixed_points = [0.0]
        if not math.isclose(r, 0.0, rel_tol=self.EPSILON, abs_tol=self.EPSILON):
            fixed_points.append((r - 1) / r)

        answer = self._answer(
            "logistic_fixed_points",
            "Computed logistic-map fixed points.",
            {"fixed_points": fixed_points},
            0.99,
        )
        return answer, [Step("Solve x=r*x*(1-x)", str(fixed_points))]

    def _solve_logistic_stability(self, p: DifferenceEquationsProblem) -> tuple[DifferenceEquationsAnswer, list[Step]]:
        r = p.data["r"]

        zero_stable = abs(r) < 1
        nonzero_exists = not math.isclose(r, 0.0, rel_tol=self.EPSILON, abs_tol=self.EPSILON)
        nonzero_stable = nonzero_exists and abs(2 - r) < 1

        if 1 < r < 3:
            classification = "nonzero fixed point stable"
        elif 0 < r < 1:
            classification = "zero fixed point stable"
        elif r > 3:
            classification = "nonzero fixed point unstable; oscillations/chaos possible depending on r"
        else:
            classification = "parameter outside standard positive logistic stability ranges"

        answer = self._answer(
            "logistic_stability",
            "Classified local stability for logistic fixed points.",
            {
                "zero_fixed_point_stable": zero_stable,
                "nonzero_fixed_point_stable": nonzero_stable,
                "classification": classification,
            },
            0.98,
        )
        return answer, [Step("Evaluate derivative at fixed points", classification)]

    def _expected_value(self, p: DifferenceEquationsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["difference_equations"])}

        if p.kind == "arithmetic_sequence":
            return {"key": "x_n", "value": d["a0"] + d["n"] * d["d"]}

        if p.kind == "geometric_sequence":
            return {"key": "x_n", "value": d["a0"] * (d["r"] ** d["n"])}

        if p.kind == "affine_explicit_solution":
            if math.isclose(d["a"], 1.0, rel_tol=self.EPSILON, abs_tol=self.EPSILON):
                value = d["x0"] + d["n"] * d["b"]
            else:
                value = (d["a"] ** d["n"]) * d["x0"] + d["b"] * (1 - d["a"] ** d["n"]) / (1 - d["a"])
            return {"key": "x_n", "value": value}

        if p.kind == "linear_homogeneous":
            return {"key": "x_n", "value": d["x0"] * (d["a"] ** d["n"])}

        if p.kind == "discrete_growth":
            return {"key": "x_n", "value": d["x0"] * ((1 + d["rate"]) ** d["n"])}

        if p.kind == "discrete_decay":
            return {"key": "x_n", "value": d["x0"] * ((1 - d["rate"]) ** d["n"])}

        if p.kind == "fibonacci_number":
            return {"key": "fibonacci", "value": self._fibonacci(d["n"])}

        if p.kind == "fibonacci_sequence":
            return {"key": "sequence", "value": [self._fibonacci(i) for i in range(d["n"] + 1)]}

        if p.kind == "affine_stability":
            return {"key": "stable", "value": abs(d["a"]) < 1}

        if p.kind == "logistic_stability":
            nonzero_exists = not math.isclose(d["r"], 0.0, rel_tol=self.EPSILON, abs_tol=self.EPSILON)
            value = nonzero_exists and abs(2 - d["r"]) < 1
            return {"key": "nonzero_fixed_point_stable", "value": value}

        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> DifferenceEquationsAnswer:
        return DifferenceEquationsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Index n is treated as a nonnegative integer.",
                "Sequences start at x0 or a0 unless stated otherwise.",
                "Affine scalar recurrence means x[n+1]=a*x[n]+b.",
                "Discrete stability means perturbations shrink as n increases.",
                "Logistic map uses x[n+1]=r*x[n]*(1-x[n]) in the standard scalar form.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for z-transform methods, closed forms for higher-order recurrences, "
                "matrix difference equations, discrete dynamical systems, or phase-line/cobweb analysis."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> DifferenceEquationsProblem:
        if isinstance(problem, DifferenceEquationsProblem):
            return problem
        return DifferenceEquationsProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _fibonacci(n: int) -> int:
        if n < 0:
            raise ValueError("n must be nonnegative.")
        if n == 0:
            return 0
        if n == 1:
            return 1
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("difference-equations", "difference equations")
            .replace("difference-equation", "difference equation")
            .replace("fixed-point", "fixed point")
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
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "difference equations": "difference_equations",
            "difference equation": "difference_equations",
            "recurrence relation": "recurrence_relation",
            "recurrence": "recurrence_relation",
            "arithmetic sequence": "arithmetic_sequence",
            "geometric sequence": "geometric_sequence",
            "affine": "affine_recurrence",
            "fixed point": "fixed_point",
            "stability": "discrete_stability",
            "linear homogeneous": "linear_homogeneous_recurrence",
            "fibonacci": "fibonacci_recurrence",
            "second order": "second_order_recurrence",
            "logistic": "logistic_map",
            "discrete growth": "discrete_growth",
            "discrete decay": "discrete_decay",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "difference_equations"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-9) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))

"""Ergodic Theory Expert Agent.

Complete ergodic-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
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
class ErgodicTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ErgodicTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ErgodicTheoryExpert(ExpertModule):
    name = "ergodic_theory"
    description = (
        "Ergodic theory expert for measure-preserving systems, invariant measures, recurrence, "
        "ergodicity, time averages, space averages, Birkhoff averages, circle rotations, finite "
        "Markov chains, mixing, symbolic shifts, entropy, and statistical behavior of dynamics."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define ergodic theory",
            "define measure preserving",
            "define birkhoff theorem",
            "time average values 1 2 3 4",
            "space average values 1 2 3 4 weights 0.1 0.2 0.3 0.4",
            "birkhoff average map expression 2*x mod 1 observable x x0 0.123 steps 10",
            "orbit mod map expression 2*x mod 1 x0 0.2 steps 5",
            "circle rotation orbit alpha 0.25 x0 0.1 steps 5",
            "circle rotation classify alpha 0.25",
            "circle rotation classify alpha 1.41421356237",
            "finite invariant check matrix 0.8 0.2;0.3 0.7 distribution 0.6 0.4",
            "stationary two state p01 0.2 p10 0.3",
            "markov ergodic two state p01 0.2 p10 0.3",
            "markov mixing two state p00 0.8 p01 0.2 p10 0.3 p11 0.7",
            "recurrence finite orbit 1 2 3 2",
            "shannon entropy probs 0.5 0.5 base 2",
            "bernoulli shift entropy probs 0.5 0.5 base 2",
            "symbolic shift count alphabet 2 length 5",
            "lyapunov average map expression r*x*(1-x) derivative r*(1-2*x) x0 0.2 steps 20 r 4",
            "invariant density uniform interval_length 1",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "ergodic theory",
            "measure preserving",
            "birkhoff",
            "time average",
            "space average",
            "orbit mod map",
            "circle rotation",
            "finite invariant",
            "stationary two state",
            "markov ergodic",
            "markov mixing",
            "recurrence finite",
            "shannon entropy",
            "bernoulli shift entropy",
            "symbolic shift",
            "lyapunov average",
            "invariant density",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "time average"):
            return self._mk("time_average", raw, {"values": self._extract_vector_after(q, "values")})
        if self._mentions(q, "space average"):
            return self._mk(
                "space_average",
                raw,
                {"values": self._extract_vector_after(q, "values"), "weights": self._extract_vector_after(q, "weights")},
            )
        if self._mentions(q, "birkhoff average"):
            return self._mk(
                "birkhoff_average_map",
                raw,
                {
                    "expression": self._extract_expression_between(raw, "expression", "observable"),
                    "observable": self._extract_expression_between(raw, "observable", "x0"),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "steps": int(self._extract_positive_number_after(q, ("steps", "n"))),
                    "parameters": self._extract_parameters(q),
                },
            )
        if self._mentions(q, "orbit mod map"):
            return self._mk(
                "orbit_mod_map",
                raw,
                {
                    "expression": self._extract_expression_between(raw, "expression", "x0"),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                    "parameters": self._extract_parameters(q),
                },
            )
        if self._mentions(q, "circle rotation orbit"):
            return self._mk(
                "circle_rotation_orbit",
                raw,
                {
                    "alpha": self._extract_number_after(q, ("alpha",)),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "steps": int(self._extract_nonnegative_number_after(q, ("steps", "n"))),
                },
            )
        if self._mentions(q, "circle rotation classify"):
            return self._mk(
                "circle_rotation_classify",
                raw,
                {"alpha": self._extract_number_after(q, ("alpha",))},
            )
        if self._mentions(q, "finite invariant check"):
            return self._mk(
                "finite_invariant_distribution_check",
                raw,
                {
                    "matrix": self._extract_matrix_after(raw, "matrix"),
                    "distribution": self._extract_vector_after(q, "distribution"),
                },
            )
        if self._mentions(q, "stationary two state"):
            return self._mk(
                "stationary_two_state",
                raw,
                {
                    "p01": self._extract_probability_after(q, ("p01",)),
                    "p10": self._extract_probability_after(q, ("p10",)),
                },
            )
        if self._mentions(q, "markov ergodic two state"):
            return self._mk(
                "markov_ergodic_two_state",
                raw,
                {
                    "p01": self._extract_probability_after(q, ("p01",)),
                    "p10": self._extract_probability_after(q, ("p10",)),
                },
            )
        if self._mentions(q, "markov mixing two state"):
            return self._mk(
                "markov_mixing_two_state",
                raw,
                {
                    "p00": self._extract_probability_after(q, ("p00",)),
                    "p01": self._extract_probability_after(q, ("p01",)),
                    "p10": self._extract_probability_after(q, ("p10",)),
                    "p11": self._extract_probability_after(q, ("p11",)),
                },
            )
        if self._mentions(q, "recurrence finite"):
            return self._mk(
                "finite_recurrence_check",
                raw,
                {"orbit": self._extract_items_after(q, "orbit")},
            )
        if self._mentions(q, "shannon entropy"):
            return self._mk(
                "shannon_entropy",
                raw,
                {
                    "probs": self._extract_vector_after(q, "probs"),
                    "base": self._extract_positive_number_after(q, ("base",), default=math.e),
                },
            )
        if self._mentions(q, "bernoulli shift entropy"):
            return self._mk(
                "bernoulli_shift_entropy",
                raw,
                {
                    "probs": self._extract_vector_after(q, "probs"),
                    "base": self._extract_positive_number_after(q, ("base",), default=math.e),
                },
            )
        if self._mentions(q, "symbolic shift count"):
            return self._mk(
                "symbolic_shift_count",
                raw,
                {
                    "alphabet": int(self._extract_positive_number_after(q, ("alphabet", "symbols"))),
                    "length": int(self._extract_nonnegative_number_after(q, ("length", "n"))),
                },
            )
        if self._mentions(q, "lyapunov average"):
            return self._mk(
                "lyapunov_average_map",
                raw,
                {
                    "expression": self._extract_expression_between(raw, "expression", "derivative"),
                    "derivative": self._extract_expression_between(raw, "derivative", "x0"),
                    "x0": self._extract_number_after(q, ("x0",)),
                    "steps": int(self._extract_positive_number_after(q, ("steps", "n"))),
                    "parameters": self._extract_parameters(q),
                },
            )
        if self._mentions(q, "invariant density uniform"):
            return self._mk(
                "uniform_invariant_density",
                raw,
                {"interval_length": self._extract_positive_number_after(q, ("interval_length", "length"))},
            )
        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        raise ValueError("Could not parse ergodic theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "time_average": self._solve_time_average,
            "space_average": self._solve_space_average,
            "birkhoff_average_map": self._solve_birkhoff_average_map,
            "orbit_mod_map": self._solve_orbit_mod_map,
            "circle_rotation_orbit": self._solve_circle_rotation_orbit,
            "circle_rotation_classify": self._solve_circle_rotation_classify,
            "finite_invariant_distribution_check": self._solve_finite_invariant_distribution_check,
            "stationary_two_state": self._solve_stationary_two_state,
            "markov_ergodic_two_state": self._solve_markov_ergodic_two_state,
            "markov_mixing_two_state": self._solve_markov_mixing_two_state,
            "finite_recurrence_check": self._solve_finite_recurrence_check,
            "shannon_entropy": self._solve_shannon_entropy,
            "bernoulli_shift_entropy": self._solve_bernoulli_shift_entropy,
            "symbolic_shift_count": self._solve_symbolic_shift_count,
            "lyapunov_average_map": self._solve_lyapunov_average_map,
            "uniform_invariant_density": self._solve_uniform_invariant_density,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown ergodic theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ErgodicTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ErgodicTheoryAnswer):
            return f"Ergodic theory result: {answer}"

        lines = [
            "Ergodic Theory Expert Decision",
            "------------------------------",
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

    def _solve_definition(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("ergodic_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_time_average(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        values = p.data["values"]
        avg = sum(values) / len(values)
        answer = self._answer("time_average", "Computed finite time average.", {"average": avg}, 0.99)
        return answer, [Step("Use arithmetic mean over orbit observations", str(avg))]

    def _solve_space_average(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        values = p.data["values"]
        weights = p.data["weights"]
        if len(values) != len(weights):
            raise ValueError("Values and weights must have same length.")
        if any(w < 0 for w in weights):
            raise ValueError("Weights must be nonnegative.")
        total_weight = sum(weights)
        if total_weight < self.EPSILON:
            raise ValueError("Weights must sum to positive value.")

        avg = sum(v * w for v, w in zip(values, weights)) / total_weight
        answer = self._answer("space_average", "Computed weighted space average.", {"average": avg}, 0.99)
        return answer, [Step("Use weighted mean with invariant-measure weights", str(avg))]

    def _solve_birkhoff_average_map(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        orbit = self._iterate_mod_map(p.data["expression"], p.data["x0"], p.data["steps"], p.data["parameters"])
        observable = self._function_x(p.data["observable"], p.data["parameters"])
        observations = [observable(x) for x in orbit[:-1]]
        avg = sum(observations) / len(observations)
        answer = self._answer(
            "birkhoff_average_map",
            "Computed finite Birkhoff time average along orbit.",
            {"average": avg, "orbit": orbit, "observations": observations},
            0.96,
        )
        return answer, [Step("Average observable values along iterated orbit", str(avg))]

    def _solve_orbit_mod_map(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        orbit = self._iterate_mod_map(p.data["expression"], p.data["x0"], p.data["steps"], p.data["parameters"])
        answer = self._answer("orbit_mod_map", "Generated orbit for map modulo 1.", {"orbit": orbit}, 0.98)
        return answer, [Step("Iterate x[n+1]=f(x[n]) mod 1", str(orbit))]

    def _solve_circle_rotation_orbit(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        x = p.data["x0"] % 1
        orbit = [x]
        for _ in range(p.data["steps"]):
            x = (x + p.data["alpha"]) % 1
            orbit.append(x)
        answer = self._answer("circle_rotation_orbit", "Generated circle rotation orbit.", {"orbit": orbit}, 0.99)
        return answer, [Step("Use x[n+1]=(x[n]+alpha) mod 1", str(orbit))]

    def _solve_circle_rotation_classify(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        alpha = p.data["alpha"]
        rational = self._looks_rational(alpha)
        if rational:
            classification = "rational rotation: periodic, not ergodic with respect to Lebesgue measure"
        else:
            classification = "likely irrational rotation: minimal and ergodic on circle with Lebesgue measure"
        answer = self._answer(
            "circle_rotation_classify",
            "Classified circle rotation by rational/irrational alpha heuristic.",
            {"rational_alpha_detected": rational, "classification": classification},
            0.90,
        )
        return answer, [Step("Circle rotation is ergodic iff alpha is irrational", classification)]

    def _solve_finite_invariant_distribution_check(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        matrix = p.data["matrix"]
        distribution = p.data["distribution"]
        self._validate_square_matrix(matrix)
        if len(distribution) != len(matrix):
            raise ValueError("Distribution length must match matrix dimension.")

        pushed = [sum(distribution[i] * matrix[i][j] for i in range(len(matrix))) for j in range(len(matrix))]
        invariant = self._vector_close(pushed, distribution)
        answer = self._answer(
            "finite_invariant_distribution_check",
            "Checked finite Markov invariant distribution condition pi P = pi.",
            {"invariant": invariant, "pushed_distribution": pushed},
            0.98,
        )
        return answer, [Step("Compute piP and compare to pi", str(invariant))]

    def _solve_stationary_two_state(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        p01 = p.data["p01"]
        p10 = p.data["p10"]
        denominator = p01 + p10
        if denominator < self.EPSILON:
            raise ValueError("p01 + p10 must be positive.")

        stationary = [p10 / denominator, p01 / denominator]
        answer = self._answer(
            "stationary_two_state",
            "Computed stationary distribution for 2-state chain.",
            {"stationary": stationary},
            0.99,
        )
        return answer, [Step("Solve pi=piP for two-state chain", str(stationary))]

    def _solve_markov_ergodic_two_state(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        irreducible = p.data["p01"] > 0 and p.data["p10"] > 0
        ergodic = irreducible
        answer = self._answer(
            "markov_ergodic_two_state",
            "Checked irreducibility-based ergodicity for two-state finite chain.",
            {"ergodic": ergodic, "irreducible": irreducible},
            0.95,
        )
        return answer, [Step("Finite two-state chain is irreducible when both cross-transition probabilities are positive", str(ergodic))]

    def _solve_markov_mixing_two_state(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        rows_valid = self._close(p.data["p00"] + p.data["p01"], 1.0) and self._close(p.data["p10"] + p.data["p11"], 1.0)
        irreducible = p.data["p01"] > 0 and p.data["p10"] > 0
        aperiodic = p.data["p00"] > 0 or p.data["p11"] > 0
        mixing = rows_valid and irreducible and aperiodic
        answer = self._answer(
            "markov_mixing_two_state",
            "Checked finite two-state Markov mixing conditions.",
            {"mixing": mixing, "rows_valid": rows_valid, "irreducible": irreducible, "aperiodic": aperiodic},
            0.95,
        )
        return answer, [Step("Finite chain mixing requires stochastic rows, irreducibility, and aperiodicity", str(mixing))]

    def _solve_finite_recurrence_check(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        orbit = p.data["orbit"]
        seen: dict[str, int] = {}
        recurrence = False
        first_repeat: dict[str, Any] | None = None
        for index, state in enumerate(orbit):
            if state in seen:
                recurrence = True
                first_repeat = {"state": state, "first_index": seen[state], "repeat_index": index}
                break
            seen[state] = index

        answer = self._answer(
            "finite_recurrence_check",
            "Checked finite orbit for recurrence/repeated state.",
            {"recurrent": recurrence, "first_repeat": first_repeat},
            0.99,
        )
        return answer, [Step("Finite recurrence appears when an orbit state repeats", str(first_repeat))]

    def _solve_shannon_entropy(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        entropy = self._entropy(p.data["probs"], p.data["base"])
        answer = self._answer("shannon_entropy", "Computed Shannon entropy.", {"entropy": entropy}, 0.99)
        return answer, [Step("Use H=-sum p log_b(p)", str(entropy))]

    def _solve_bernoulli_shift_entropy(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        entropy = self._entropy(p.data["probs"], p.data["base"])
        answer = self._answer("bernoulli_shift_entropy", "Computed Bernoulli shift metric entropy.", {"entropy": entropy}, 0.99)
        return answer, [Step("Bernoulli shift entropy equals Shannon entropy of symbol probabilities", str(entropy))]

    def _solve_symbolic_shift_count(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        count = p.data["alphabet"] ** p.data["length"]
        answer = self._answer("symbolic_shift_count", "Counted full-shift words of fixed length.", {"count": count}, 0.99)
        return answer, [Step("Full shift word count is alphabet_size^length", str(count))]

    def _solve_lyapunov_average_map(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        f = self._function_x(p.data["expression"], p.data["parameters"])
        derivative = self._function_x(p.data["derivative"], p.data["parameters"])
        x = p.data["x0"]
        total = 0.0
        used = 0

        for _ in range(p.data["steps"]):
            d_value = abs(derivative(x))
            if d_value > self.EPSILON:
                total += math.log(d_value)
                used += 1
            x = f(x)

        average = total / used if used else float("-inf")
        answer = self._answer(
            "lyapunov_average_map",
            "Computed finite-orbit average log derivative.",
            {"average_log_derivative": average},
            0.90,
        )
        return answer, [Step("Average log|f'(x_n)| along orbit", str(average))]

    def _solve_uniform_invariant_density(self, p: ErgodicTheoryProblem) -> tuple[ErgodicTheoryAnswer, list[Step]]:
        density = 1 / p.data["interval_length"]
        answer = self._answer("uniform_invariant_density", "Computed uniform probability density over interval.", {"density": density}, 0.99)
        return answer, [Step("Uniform density over interval length L is 1/L", str(density))]

    def _expected_value(self, p: ErgodicTheoryProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "time_average":
            return {"key": "average", "value": sum(d["values"]) / len(d["values"])}
        if p.kind == "space_average":
            total_weight = sum(d["weights"])
            return {"key": "average", "value": sum(v * w / total_weight for v, w in zip(d["values"], d["weights"]))}
        if p.kind == "circle_rotation_orbit":
            x = d["x0"] % 1
            orbit = [x]
            for _ in range(d["steps"]):
                x = (x + d["alpha"]) % 1
                orbit.append(x)
            return {"key": "orbit", "value": orbit}
        if p.kind == "stationary_two_state":
            denominator = d["p01"] + d["p10"]
            return {"key": "stationary", "value": [d["p10"] / denominator, d["p01"] / denominator]}
        if p.kind == "symbolic_shift_count":
            return {"key": "count", "value": d["alphabet"] ** d["length"]}
        if p.kind == "uniform_invariant_density":
            return {"key": "density", "value": 1 / d["interval_length"]}
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ErgodicTheoryAnswer:
        return ErgodicTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Maps on the unit interval are interpreted modulo 1 when explicitly requested.",
                "Finite Birkhoff averages are numerical approximations, not proof of convergence.",
                "Circle rotation rationality is detected heuristically from decimal input.",
                "Finite Markov chains are interpreted with row-stochastic transition matrices.",
                "Entropy ignores zero-probability symbols in p log p sums.",
                "Symbolic shift count assumes full shift with no forbidden words.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for rigorous ergodicity proofs, invariant measure construction, transfer operators, mixing rates, entropy of subshifts of finite type, Poincare recurrence, or spectral methods."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> ErgodicTheoryProblem:
        if isinstance(problem, ErgodicTheoryProblem):
            return problem
        return ErgodicTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return ErgodicTheoryProblem(kind=kind, raw_query=raw_query, data=data).__dict__

    def _to_expr(self, expression: str, parameters: dict[str, float]) -> sp.Expr:
        x = sp.Symbol("x")
        local_dict: dict[str, Any] = {
            "x": x,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "log": sp.log,
            "sqrt": sp.sqrt,
            "pi": sp.pi,
            "e": sp.E,
        }
        for name in parameters:
            local_dict[name] = sp.Symbol(name)

        cleaned = expression.replace("^", "**")
        cleaned = re.sub(r"\bmod\s*1\b", "", cleaned, flags=re.IGNORECASE).strip()
        return parse_expr(
            cleaned,
            local_dict=local_dict,
            transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )

    def _function_x(self, expression: str, parameters: dict[str, float]):
        x = sp.Symbol("x")
        expr = self._to_expr(expression, parameters)
        substitutions = {sp.Symbol(name): value for name, value in parameters.items()}
        return sp.lambdify(x, expr.subs(substitutions), "math")

    def _iterate_mod_map(self, expression: str, x0: float, steps: int, parameters: dict[str, float]) -> list[float]:
        f = self._function_x(expression, parameters)
        x = x0 % 1
        orbit = [x]
        for _ in range(steps):
            x = f(x) % 1
            orbit.append(x)
        return orbit

    @staticmethod
    def _validate_square_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        n = len(matrix)
        if any(len(row) != n for row in matrix):
            raise ValueError("Matrix must be square.")

    @staticmethod
    def _looks_rational(value: float) -> bool:
        fraction = Fraction(value).limit_denominator(10_000)
        return abs(float(fraction) - value) < 1e-12

    def _entropy(self, probs: list[float], base: float) -> float:
        if not probs:
            raise ValueError("Probability vector cannot be empty.")
        if any(p < 0 for p in probs):
            raise ValueError("Probabilities must be nonnegative.")
        total = sum(probs)
        if total < self.EPSILON:
            raise ValueError("Probabilities must sum to positive value.")

        normalized = [p / total for p in probs]
        if abs(sum(normalized) - 1.0) > 1e-8:
            raise ValueError("Normalized probabilities must sum to 1.")
        if base <= 0 or abs(base - 1.0) < self.EPSILON:
            raise ValueError("Log base must be positive and not equal to 1.")

        return -sum(p * (math.log(p) / math.log(base)) for p in normalized if p > 0)

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("ergodic-theory", "ergodic theory")
            .replace("measure-preserving", "measure preserving")
            .replace("time-average", "time average")
            .replace("space-average", "space average")
            .replace("circle-rotation", "circle rotation")
            .replace("modulo", "mod")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_between(raw: str, start: str, end: str) -> str:
        low = raw.lower()
        start_index = low.find(start.lower())
        if start_index == -1:
            raise ValueError(f"Could not find expression start: {start}")
        content_start = start_index + len(start)
        end_index = low.find(end.lower(), content_start)
        if end_index == -1 or end_index <= content_start:
            raise ValueError(f"Could not find expression end: {end}")
        return raw[content_start:end_index].strip()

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

    @classmethod
    def _extract_probability_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value > 1 and value <= 100:
            value = value / 100.0
        if value < 0 or value > 1:
            raise ValueError(f"{anchors[0]} must be between 0 and 1.")
        return value

    @staticmethod
    def _extract_vector_after(query: str, phrase: str) -> list[float]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")

        body = query[idx + len(phrase):]
        body = re.split(
            r"\s+weights\s+|\s+base\s+|\s+matrix\s+|\s+distribution\s+|"
            r"\s+p01\s+|\s+p10\s+|\s+steps\s+|\s+x0\s+|\s+alpha\s+",
            body,
            maxsplit=1,
        )[0]

        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @staticmethod
    def _extract_items_after(query: str, phrase: str) -> list[str]:
        idx = query.find(phrase)
        if idx == -1:
            raise ValueError(f"Could not find items phrase: {phrase}")
        body = query[idx + len(phrase):]
        items = re.findall(r"[a-zA-Z0-9_.-]+", body)
        if not items:
            raise ValueError(f"No items found after {phrase}.")
        return items

    @staticmethod
    def _extract_matrix_after(raw: str, phrase: str) -> list[list[float]]:
        idx = raw.lower().find(phrase.lower())
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")

        body = raw[idx + len(phrase):]
        body = re.split(r"\s+distribution\s+", body, maxsplit=1, flags=re.IGNORECASE)[0]
        rows = [row.strip() for row in body.split(";") if row.strip()]
        matrix = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)
        if not matrix:
            raise ValueError("No matrix values found.")
        return matrix

    @staticmethod
    def _extract_parameters(query: str) -> dict[str, float]:
        reserved = {
            "x0",
            "steps",
            "n",
            "base",
            "alpha",
            "interval_length",
            "alphabet",
            "length",
            "p00",
            "p01",
            "p10",
            "p11",
            "weights",
            "values",
            "distribution",
            "matrix",
        }
        parameters: dict[str, float] = {}
        for name, value in re.findall(r"\b([a-zA-Z]\w*)\b\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", query):
            if name not in reserved and name not in {"expression", "observable", "derivative"}:
                parameters[name] = float(value)
        return parameters

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "ergodic theory": "ergodic_theory",
            "measure preserving": "measure_preserving",
            "invariant": "invariant_measure",
            "birkhoff": "birkhoff_ergodic_theorem",
            "time average": "time_average",
            "space average": "space_average",
            "recurrence": "poincare_recurrence",
            "mixing": "mixing",
            "entropy": "entropy",
            "circle rotation": "circle_rotation",
            "markov": "markov_shift",
            "symbolic": "symbolic_dynamics",
            "lyapunov": "lyapunov_exponent",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "ergodic_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _vector_close(cls, actual: list[float], expected: list[float], tol: float = 1e-8) -> bool:
        return len(actual) == len(expected) and all(cls._close(a, b, tol) for a, b in zip(actual, expected))

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
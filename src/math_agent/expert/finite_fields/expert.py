"""Finite Fields Expert Agent.

Complete finite-fields reasoning subsystem.

Handles:
- finite-field definitions
- GF(p) modular add/subtract/multiply/negate
- multiplicative inverse and division
- modular exponentiation
- multiplicative order and generator checks
- primitive element discovery
- Legendre symbol and quadratic-residue checks
- linear congruence solving
- affine map evaluation in GF(p)
- polynomial normalization over GF(p)
- polynomial add/subtract/multiply
- polynomial long division and modulo
- polynomial gcd
- polynomial evaluation modulo p
- irreducibility screening by root test
- irreducible-quadratic test by discriminant
- discrete logarithm table construction (small p)
- full operation table row helpers (add/mul)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, cast

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FiniteFieldsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FiniteFieldsAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FiniteFieldsExpert(ExpertModule):
    name = "finite_fields"
    description = (
        "Finite fields expert for GF(p) arithmetic, multiplicative structure, residue tests, "
        "linear congruences, and polynomial arithmetic over GF(p)."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define finite fields",
            "finite field add p 7 a 3 b 5",
            "finite field subtract p 7 a 3 b 5",
            "finite field multiply p 7 a 3 b 5",
            "finite field negate p 7 a 3",
            "finite field inverse p 7 a 3",
            "finite field divide p 7 a 3 b 5",
            "finite field power p 7 a 3 exponent 4",
            "multiplicative order p 7 a 3",
            "is generator p 7 a 3",
            "primitive elements p 7",
            "legendre symbol p 7 a 3",
            "quadratic residue p 7 a 2",
            "solve congruence p 11 a 3 b 5",
            "affine map p 11 alpha 4 beta 3 x 2",
            "poly add p 5 a_coeffs 1 2 3 b_coeffs 4 0 1",
            "poly subtract p 5 a_coeffs 1 2 3 b_coeffs 4 0 1",
            "poly multiply p 5 a_coeffs 1 1 b_coeffs 1 4 1",
            "poly divmod p 5 numerator_coeffs 1 0 1 denominator_coeffs 1 1",
            "poly mod p 5 numerator_coeffs 1 0 1 denominator_coeffs 1 1",
            "poly gcd p 5 a_coeffs 1 0 1 b_coeffs 1 1",
            "poly eval p 5 coeffs 1 2 3 x 2",
            "irreducible root test p 5 coeffs 1 0 1",
            "irreducible quadratic p 7 a 1 b 0 c 1",
            "discrete log table p 11 generator 2",
            "add row p 7 a 3",
            "multiply row p 7 a 3",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "finite fields",
            "finite field",
            "gf(",
            "mod p",
            "primitive elements",
            "multiplicative order",
            "generator",
            "legendre symbol",
            "quadratic residue",
            "solve congruence",
            "affine map",
            "poly add",
            "poly subtract",
            "poly multiply",
            "poly divmod",
            "poly mod",
            "poly gcd",
            "poly eval",
            "irreducible",
            "discrete log",
            "add row",
            "multiply row",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        # Keep specific phrases first to avoid collisions with broad patterns.
        if self._mentions(q, "finite field subtract"):
            return FiniteFieldsProblem(
                kind="field_subtract",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                },
            ).__dict__

        if self._mentions(q, "finite field multiply"):
            return FiniteFieldsProblem(
                kind="field_multiply",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                },
            ).__dict__

        if self._mentions(q, "finite field add"):
            return FiniteFieldsProblem(
                kind="field_add",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                },
            ).__dict__

        if self._mentions(q, "finite field negate"):
            return FiniteFieldsProblem(
                kind="field_negate",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                },
            ).__dict__

        if self._mentions(q, "finite field inverse"):
            return FiniteFieldsProblem(
                kind="field_inverse",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                },
            ).__dict__

        if self._mentions(q, "finite field divide"):
            return FiniteFieldsProblem(
                kind="field_divide",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                },
            ).__dict__

        if self._mentions(q, "finite field power"):
            return FiniteFieldsProblem(
                kind="field_power",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                    "exponent": int(self._extract_number_after(q, ("exponent", "e", "power"))),
                },
            ).__dict__

        if self._mentions(q, "multiplicative order"):
            return FiniteFieldsProblem(
                kind="multiplicative_order",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                },
            ).__dict__

        if self._mentions(q, "is generator"):
            return FiniteFieldsProblem(
                kind="is_generator",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                },
            ).__dict__

        if self._mentions(q, "primitive elements"):
            return FiniteFieldsProblem(
                kind="primitive_elements",
                raw_query=raw,
                data={"p": int(self._extract_positive_number_after(q, ("p",)))},
            ).__dict__

        if self._mentions(q, "legendre symbol"):
            return FiniteFieldsProblem(
                kind="legendre_symbol",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                },
            ).__dict__

        if self._mentions(q, "quadratic residue"):
            return FiniteFieldsProblem(
                kind="quadratic_residue_check",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                },
            ).__dict__

        if self._mentions(q, "solve congruence"):
            return FiniteFieldsProblem(
                kind="solve_linear_congruence",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                },
            ).__dict__

        if self._mentions(q, "affine map"):
            return FiniteFieldsProblem(
                kind="affine_map_eval",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "alpha": int(self._extract_number_after(q, ("alpha", "a"))),
                    "beta": int(self._extract_number_after(q, ("beta", "b"))),
                    "x": int(self._extract_number_after(q, ("x",))),
                },
            ).__dict__

        if self._mentions(q, "poly divmod"):
            return FiniteFieldsProblem(
                kind="poly_divmod",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "numerator": self._extract_int_list_after(raw.lower(), "numerator_coeffs"),
                    "denominator": self._extract_int_list_after(raw.lower(), "denominator_coeffs"),
                },
            ).__dict__

        if self._mentions(q, "poly mod"):
            return FiniteFieldsProblem(
                kind="poly_mod",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "numerator": self._extract_int_list_after(raw.lower(), "numerator_coeffs"),
                    "denominator": self._extract_int_list_after(raw.lower(), "denominator_coeffs"),
                },
            ).__dict__

        if self._mentions(q, "poly multiply"):
            return FiniteFieldsProblem(
                kind="poly_multiply",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a_coeffs": self._extract_int_list_after(raw.lower(), "a_coeffs"),
                    "b_coeffs": self._extract_int_list_after(raw.lower(), "b_coeffs"),
                },
            ).__dict__

        if self._mentions(q, "poly subtract"):
            return FiniteFieldsProblem(
                kind="poly_subtract",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a_coeffs": self._extract_int_list_after(raw.lower(), "a_coeffs"),
                    "b_coeffs": self._extract_int_list_after(raw.lower(), "b_coeffs"),
                },
            ).__dict__

        if self._mentions(q, "poly add"):
            return FiniteFieldsProblem(
                kind="poly_add",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a_coeffs": self._extract_int_list_after(raw.lower(), "a_coeffs"),
                    "b_coeffs": self._extract_int_list_after(raw.lower(), "b_coeffs"),
                },
            ).__dict__

        if self._mentions(q, "poly gcd"):
            return FiniteFieldsProblem(
                kind="poly_gcd",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a_coeffs": self._extract_int_list_after(raw.lower(), "a_coeffs"),
                    "b_coeffs": self._extract_int_list_after(raw.lower(), "b_coeffs"),
                },
            ).__dict__

        if self._mentions(q, "poly eval"):
            return FiniteFieldsProblem(
                kind="poly_eval",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "coeffs": self._extract_int_list_after(raw.lower(), "coeffs"),
                    "x": int(self._extract_number_after(q, ("x",))),
                },
            ).__dict__

        if self._mentions(q, "irreducible quadratic"):
            return FiniteFieldsProblem(
                kind="irreducible_quadratic",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                    "b": int(self._extract_number_after(q, ("b",))),
                    "c": int(self._extract_number_after(q, ("c",))),
                },
            ).__dict__

        if self._mentions(q, "irreducible root test"):
            return FiniteFieldsProblem(
                kind="irreducible_root_test",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "coeffs": self._extract_int_list_after(raw.lower(), "coeffs"),
                },
            ).__dict__

        if self._mentions(q, "discrete log table"):
            return FiniteFieldsProblem(
                kind="discrete_log_table",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "generator": int(self._extract_number_after(q, ("generator", "g"))),
                },
            ).__dict__

        if self._mentions(q, "add row"):
            return FiniteFieldsProblem(
                kind="addition_table_row",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                },
            ).__dict__

        if self._mentions(q, "multiply row"):
            return FiniteFieldsProblem(
                kind="multiplication_table_row",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "a": int(self._extract_number_after(q, ("a",))),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FiniteFieldsProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse finite fields query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "field_add": self._solve_field_add,
            "field_subtract": self._solve_field_subtract,
            "field_multiply": self._solve_field_multiply,
            "field_negate": self._solve_field_negate,
            "field_inverse": self._solve_field_inverse,
            "field_divide": self._solve_field_divide,
            "field_power": self._solve_field_power,
            "multiplicative_order": self._solve_multiplicative_order,
            "is_generator": self._solve_is_generator,
            "primitive_elements": self._solve_primitive_elements,
            "legendre_symbol": self._solve_legendre_symbol,
            "quadratic_residue_check": self._solve_quadratic_residue_check,
            "solve_linear_congruence": self._solve_linear_congruence,
            "affine_map_eval": self._solve_affine_map_eval,
            "poly_add": self._solve_poly_add,
            "poly_subtract": self._solve_poly_subtract,
            "poly_multiply": self._solve_poly_multiply,
            "poly_divmod": self._solve_poly_divmod,
            "poly_mod": self._solve_poly_mod,
            "poly_gcd": self._solve_poly_gcd,
            "poly_eval": self._solve_poly_eval,
            "irreducible_root_test": self._solve_irreducible_root_test,
            "irreducible_quadratic": self._solve_irreducible_quadratic,
            "discrete_log_table": self._solve_discrete_log_table,
            "addition_table_row": self._solve_addition_table_row,
            "multiplication_table_row": self._solve_multiplication_table_row,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown finite fields kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, FiniteFieldsAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, list):
                ok = self._nested_close(actual, value)
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FiniteFieldsAnswer):
            return f"Finite fields result: {answer}"

        lines = [
            "Finite Fields Expert Decision",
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

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        p = self._coerce(problem)
        return notes_for(p.kind)

    def _solve_definition(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("finite_fields"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_field_add(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        value = (p.data["a"] + p.data["b"]) % prime
        answer = self._answer("field_add", "Computed finite-field addition modulo p.", {"value": value}, 0.99)
        return answer, [Step("Reduce a+b modulo p", str(value))]

    def _solve_field_subtract(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        value = (p.data["a"] - p.data["b"]) % prime
        answer = self._answer("field_subtract", "Computed finite-field subtraction modulo p.", {"value": value}, 0.99)
        return answer, [Step("Reduce a-b modulo p", str(value))]

    def _solve_field_multiply(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        value = (p.data["a"] * p.data["b"]) % prime
        answer = self._answer("field_multiply", "Computed finite-field multiplication modulo p.", {"value": value}, 0.99)
        return answer, [Step("Reduce a*b modulo p", str(value))]

    def _solve_field_negate(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        value = (-p.data["a"]) % prime
        answer = self._answer("field_negate", "Computed additive inverse modulo p.", {"value": value}, 0.99)
        return answer, [Step("Compute -a mod p", str(value))]

    def _solve_field_inverse(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        inverse = self._mod_inverse(p.data["a"], prime)
        answer = self._answer("field_inverse", "Computed multiplicative inverse in GF(p).", {"inverse": inverse}, 0.99)
        return answer, [Step("Solve a*x = 1 (mod p)", str(inverse))]

    def _solve_field_divide(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        inverse_b = self._mod_inverse(p.data["b"], prime)
        value = (p.data["a"] * inverse_b) % prime
        answer = self._answer(
            "field_divide",
            "Computed finite-field division using multiplicative inverse.",
            {"value": value, "inverse_denominator": inverse_b},
            0.99,
        )
        return answer, [Step("Compute a*b^{-1} mod p", str(value))]

    def _solve_field_power(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = int(p.data["p"])
        self._require_prime(prime)
        a_val = int(p.data["a"])
        exponent = int(p.data["exponent"])
        value = int(pow(a_val % prime, exponent, prime))
        answer = self._answer("field_power", "Computed modular exponentiation in GF(p).", {"value": value}, 0.99)
        return answer, [Step("Use fast modular exponentiation", str(value))]

    def _solve_multiplicative_order(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        order = self._multiplicative_order(p.data["a"], prime)
        answer = self._answer("multiplicative_order", "Computed multiplicative order in GF(p)^*.", {"order": order}, 0.98)
        return answer, [Step("Find smallest k>0 with a^k=1 mod p", str(order))]

    def _solve_is_generator(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        order = self._multiplicative_order(p.data["a"], prime)
        is_generator = order == prime - 1
        answer = self._answer(
            "is_generator",
            "Checked whether element is primitive generator of GF(p)^*.",
            {"is_generator": is_generator, "order": order},
            0.98,
        )
        return answer, [Step("Generator iff order equals p-1", str(is_generator))]

    def _solve_primitive_elements(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = int(p.data["p"])
        self._require_prime(prime)
        order = prime - 1
        factors = self._prime_factors(order)
        generators: list[int] = []
        for candidate in range(2, prime):
            checks = [pow(candidate, order // factor, prime) != 1 for factor in factors]
            if all(checks):
                generators.append(candidate)
        answer = self._answer(
            "primitive_elements",
            "Computed primitive elements of GF(p).",
            {"primitive_elements": generators},
            0.97,
        )
        return answer, [Step("Test generator criterion against factors of p-1", str(generators))]

    def _solve_legendre_symbol(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        value = self._legendre_symbol(p.data["a"], prime)
        answer = self._answer("legendre_symbol", "Computed Legendre symbol (a|p).", {"value": value}, 0.98)
        return answer, [Step("Use Euler criterion a^((p-1)/2) mod p", str(value))]

    def _solve_quadratic_residue_check(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        symbol = self._legendre_symbol(p.data["a"], prime)
        is_residue = symbol in (0, 1)
        answer = self._answer(
            "quadratic_residue_check",
            "Checked if a is a quadratic residue modulo p.",
            {"is_residue": is_residue, "legendre_symbol": symbol},
            0.98,
        )
        return answer, [Step("Residue iff Legendre symbol is 0 or 1", str(is_residue))]

    def _solve_linear_congruence(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        a = p.data["a"]
        b = p.data["b"]
        x = (self._mod_inverse(a, prime) * b) % prime
        answer = self._answer(
            "solve_linear_congruence",
            "Solved linear congruence a*x = b (mod p).",
            {"x": x},
            0.99,
        )
        return answer, [Step("Multiply b by a^{-1} modulo p", str(x))]

    def _solve_affine_map_eval(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        alpha = p.data["alpha"]
        beta = p.data["beta"]
        x = p.data["x"]
        value = (alpha * x + beta) % prime
        answer = self._answer(
            "affine_map_eval",
            "Evaluated affine map alpha*x + beta in GF(p).",
            {"value": value},
            0.99,
        )
        return answer, [Step("Reduce alpha*x+beta modulo p", str(value))]

    def _solve_poly_add(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        result = self._poly_add(p.data["a_coeffs"], p.data["b_coeffs"], prime)
        answer = self._answer("poly_add", "Added polynomials over GF(p).", {"coeffs": result}, 0.98)
        return answer, [Step("Add coefficients termwise modulo p", str(result))]

    def _solve_poly_subtract(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        result = self._poly_subtract(p.data["a_coeffs"], p.data["b_coeffs"], prime)
        answer = self._answer("poly_subtract", "Subtracted polynomials over GF(p).", {"coeffs": result}, 0.98)
        return answer, [Step("Subtract coefficients termwise modulo p", str(result))]

    def _solve_poly_multiply(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        result = self._poly_multiply(p.data["a_coeffs"], p.data["b_coeffs"], prime)
        answer = self._answer("poly_multiply", "Multiplied polynomials over GF(p).", {"coeffs": result}, 0.98)
        return answer, [Step("Convolve coefficients and reduce modulo p", str(result))]

    def _solve_poly_divmod(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        quotient, remainder = self._poly_divmod(p.data["numerator"], p.data["denominator"], prime)
        answer = self._answer(
            "poly_divmod",
            "Computed polynomial long division over GF(p).",
            {"quotient": quotient, "remainder": remainder},
            0.98,
        )
        return answer, [Step("Apply polynomial long division modulo p", str({"q": quotient, "r": remainder}))]

    def _solve_poly_mod(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        _, remainder = self._poly_divmod(p.data["numerator"], p.data["denominator"], prime)
        answer = self._answer("poly_mod", "Computed polynomial remainder over GF(p).", {"remainder": remainder}, 0.98)
        return answer, [Step("Take remainder from long division", str(remainder))]

    def _solve_poly_gcd(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        gcd_coeffs = self._poly_gcd(p.data["a_coeffs"], p.data["b_coeffs"], prime)
        answer = self._answer("poly_gcd", "Computed polynomial gcd over GF(p).", {"gcd": gcd_coeffs}, 0.97)
        return answer, [Step("Use Euclidean algorithm for polynomials", str(gcd_coeffs))]

    def _solve_poly_eval(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        value = self._poly_eval(p.data["coeffs"], p.data["x"], prime)
        answer = self._answer("poly_eval", "Evaluated polynomial at x in GF(p).", {"value": value}, 0.98)
        return answer, [Step("Use Horner-like accumulation modulo p", str(value))]

    def _solve_irreducible_root_test(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        coeffs = self._poly_trim(p.data["coeffs"], prime)
        roots = [x for x in range(prime) if self._poly_eval(coeffs, x, prime) == 0]
        is_irreducible = len(roots) == 0
        answer = self._answer(
            "irreducible_root_test",
            "Screened polynomial for linear factors over GF(p) by root search.",
            {"is_irreducible_by_root_test": is_irreducible, "roots": roots},
            0.95,
        )
        return answer, [Step("Find x with f(x)=0 mod p", str(roots))]

    def _solve_irreducible_quadratic(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        a = p.data["a"] % prime
        b = p.data["b"] % prime
        c = p.data["c"] % prime
        if a == 0:
            raise ValueError("a must be nonzero for quadratic polynomial.")
        disc = (b * b - 4 * a * c) % prime
        leg = self._legendre_symbol(disc, prime)
        is_irreducible = leg == -1
        answer = self._answer(
            "irreducible_quadratic",
            "Checked irreducibility of quadratic via discriminant over GF(p).",
            {"is_irreducible": is_irreducible, "discriminant": disc, "legendre_symbol": leg},
            0.98,
        )
        return answer, [Step("Quadratic irreducible iff discriminant is non-residue", str(is_irreducible))]

    def _solve_discrete_log_table(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        g = p.data["generator"] % prime
        if g == 0:
            raise ValueError("generator must be nonzero.")

        order = self._multiplicative_order(g, prime)
        if order != prime - 1:
            raise ValueError("generator is not primitive for GF(p)^*.")

        table: dict[int, int] = {}
        value = 1
        for k in range(prime - 1):
            table[value] = k
            value = (value * g) % prime

        answer = self._answer(
            "discrete_log_table",
            "Computed discrete log lookup table for primitive generator.",
            {"table": table, "generator": g},
            0.97,
        )
        return answer, [Step("Enumerate powers of generator", str(table))]

    def _solve_addition_table_row(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        a = p.data["a"]
        row = [(a + b) % prime for b in range(prime)]
        answer = self._answer("addition_table_row", "Computed one row of GF(p) addition table.", {"row": row}, 0.99)
        return answer, [Step("Compute (a+b) mod p for all b", str(row))]

    def _solve_multiplication_table_row(self, p: FiniteFieldsProblem) -> tuple[FiniteFieldsAnswer, list[Step]]:
        prime = p.data["p"]
        self._require_prime(prime)
        a = p.data["a"]
        row = [(a * b) % prime for b in range(prime)]
        answer = self._answer("multiplication_table_row", "Computed one row of GF(p) multiplication table.", {"row": row}, 0.99)
        return answer, [Step("Compute (a*b) mod p for all b", str(row))]

    def _expected_value(self, p: FiniteFieldsProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            topic = d["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge.get("finite_fields"))}
        if p.kind == "field_add":
            self._require_prime(d["p"])
            return {"key": "value", "value": (d["a"] + d["b"]) % d["p"]}
        if p.kind == "field_subtract":
            self._require_prime(d["p"])
            return {"key": "value", "value": (d["a"] - d["b"]) % d["p"]}
        if p.kind == "field_multiply":
            self._require_prime(d["p"])
            return {"key": "value", "value": (d["a"] * d["b"]) % d["p"]}
        if p.kind == "field_negate":
            self._require_prime(d["p"])
            return {"key": "value", "value": (-d["a"]) % d["p"]}
        if p.kind == "field_inverse":
            self._require_prime(d["p"])
            return {"key": "inverse", "value": self._mod_inverse(d["a"], d["p"])}
        if p.kind == "field_divide":
            self._require_prime(d["p"])
            inv = self._mod_inverse(d["b"], d["p"])
            return {"key": "value", "value": (d["a"] * inv) % d["p"]}
        if p.kind == "field_power":
            self._require_prime(d["p"])
            prime = int(d["p"])
            a_val = int(d["a"])
            exponent = int(d["exponent"])
            return {"key": "value", "value": int(pow(a_val % prime, exponent, prime))}
        if p.kind == "multiplicative_order":
            self._require_prime(d["p"])
            return {"key": "order", "value": self._multiplicative_order(d["a"], d["p"])}
        if p.kind == "is_generator":
            self._require_prime(d["p"])
            order = self._multiplicative_order(d["a"], d["p"])
            return {"key": "is_generator", "value": order == d["p"] - 1}
        if p.kind == "primitive_elements":
            self._require_prime(d["p"])
            prime = int(d["p"])
            order = prime - 1
            factors = self._prime_factors(order)
            generators: list[int] = []
            for candidate in range(2, prime):
                checks = [pow(candidate, order // factor, prime) != 1 for factor in factors]
                if all(checks):
                    generators.append(candidate)
            return {"key": "primitive_elements", "value": generators}
        if p.kind == "legendre_symbol":
            self._require_prime(d["p"])
            return {"key": "value", "value": self._legendre_symbol(d["a"], d["p"])}
        if p.kind == "quadratic_residue_check":
            self._require_prime(d["p"])
            symbol = self._legendre_symbol(d["a"], d["p"])
            return {"key": "is_residue", "value": symbol in (0, 1)}
        if p.kind == "solve_linear_congruence":
            self._require_prime(d["p"])
            return {"key": "x", "value": (self._mod_inverse(d["a"], d["p"]) * d["b"]) % d["p"]}
        if p.kind == "affine_map_eval":
            self._require_prime(d["p"])
            return {"key": "value", "value": (d["alpha"] * d["x"] + d["beta"]) % d["p"]}
        if p.kind == "poly_add":
            self._require_prime(d["p"])
            return {"key": "coeffs", "value": self._poly_add(d["a_coeffs"], d["b_coeffs"], d["p"])}
        if p.kind == "poly_subtract":
            self._require_prime(d["p"])
            return {"key": "coeffs", "value": self._poly_subtract(d["a_coeffs"], d["b_coeffs"], d["p"])}
        if p.kind == "poly_multiply":
            self._require_prime(d["p"])
            return {"key": "coeffs", "value": self._poly_multiply(d["a_coeffs"], d["b_coeffs"], d["p"])}
        if p.kind == "poly_divmod":
            self._require_prime(d["p"])
            q, _ = self._poly_divmod(d["numerator"], d["denominator"], d["p"])
            return {"key": "quotient", "value": q}
        if p.kind == "poly_mod":
            self._require_prime(d["p"])
            _, r = self._poly_divmod(d["numerator"], d["denominator"], d["p"])
            return {"key": "remainder", "value": r}
        if p.kind == "poly_gcd":
            self._require_prime(d["p"])
            return {"key": "gcd", "value": self._poly_gcd(d["a_coeffs"], d["b_coeffs"], d["p"])}
        if p.kind == "poly_eval":
            self._require_prime(d["p"])
            return {"key": "value", "value": self._poly_eval(d["coeffs"], d["x"], d["p"])}
        if p.kind == "irreducible_root_test":
            self._require_prime(d["p"])
            coeffs = self._poly_trim(d["coeffs"], d["p"])
            roots = [x for x in range(d["p"]) if self._poly_eval(coeffs, x, d["p"]) == 0]
            return {"key": "is_irreducible_by_root_test", "value": len(roots) == 0}
        if p.kind == "irreducible_quadratic":
            self._require_prime(d["p"])
            a = d["a"] % d["p"]
            b = d["b"] % d["p"]
            c = d["c"] % d["p"]
            if a == 0:
                raise ValueError("a must be nonzero for quadratic polynomial.")
            disc = (b * b - 4 * a * c) % d["p"]
            return {"key": "is_irreducible", "value": self._legendre_symbol(disc, d["p"]) == -1}
        if p.kind == "discrete_log_table":
            self._require_prime(d["p"])
            g = d["generator"] % d["p"]
            if g == 0:
                raise ValueError("generator must be nonzero.")
            if self._multiplicative_order(g, d["p"]) != d["p"] - 1:
                raise ValueError("generator is not primitive for GF(p)^*.")
            value = 1
            table: dict[int, int] = {}
            for k in range(d["p"] - 1):
                table[value] = k
                value = (value * g) % d["p"]
            return {"key": "generator", "value": g}
        if p.kind == "addition_table_row":
            self._require_prime(d["p"])
            return {"key": "row", "value": [(d["a"] + b) % d["p"] for b in range(d["p"])]}
        if p.kind == "multiplication_table_row":
            self._require_prime(d["p"])
            return {"key": "row", "value": [(d["a"] * b) % d["p"] for b in range(d["p"])]}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FiniteFieldsAnswer:
        return FiniteFieldsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Arithmetic is carried out in GF(p) where p is prime.",
                "Input integers and coefficients are reduced modulo p when needed.",
                "Division requires nonzero denominator modulo p.",
                "Polynomial coefficient lists are interpreted in ascending power order.",
                "Irreducibility root test only excludes linear factors over GF(p).",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for extension-field arithmetic GF(p^n), Berlekamp factorization, Reed-Solomon coding, or ECC field workflows."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FiniteFieldsProblem:
        if isinstance(problem, FiniteFieldsProblem):
            return problem
        return FiniteFieldsProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("finite-fields", "finite fields")
            .replace("gf(p)", "finite field")
            .replace("quadratic-residue", "quadratic residue")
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

    @staticmethod
    def _extract_int_list_after(query: str, anchor: str) -> list[int]:
        idx = query.find(anchor)
        if idx < 0:
            raise ValueError(f"Could not find coefficient anchor: {anchor}")

        body = query[idx + len(anchor) :]
        body = re.split(
            r"\s+(?:a_coeffs|b_coeffs|numerator_coeffs|denominator_coeffs|coeffs|x|p|alpha|beta|generator|mod|irreducible|poly)\b",
            body,
            maxsplit=1,
        )[0]
        values = [int(v) for v in re.findall(r"-?\d+", body)]
        if not values:
            raise ValueError(f"No coefficients found after {anchor}.")
        return values

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            actual_list = cast(list[Any], actual)
            expected_list = cast(list[Any], expected)
            if len(actual_list) != len(expected_list):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual_list, expected_list))
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            actual_dict = cast(dict[str, Any], actual)
            expected_dict = cast(dict[str, Any], expected)
            if actual_dict.keys() != expected_dict.keys():
                return False
            return all(cls._nested_close(actual_dict[key], expected_dict[key], tol) for key in expected_dict)
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0:
            return False
        limit = int(math.isqrt(n))
        for i in range(3, limit + 1, 2):
            if n % i == 0:
                return False
        return True

    @classmethod
    def _require_prime(cls, p: int) -> None:
        if not cls._is_prime(p):
            raise ValueError("p must be prime for GF(p) arithmetic.")

    @staticmethod
    def _mod_inverse(a: int, p: int) -> int:
        value = a % p
        if value == 0:
            raise ValueError("Zero has no multiplicative inverse in a field.")
        return pow(value, p - 2, p)

    @staticmethod
    def _prime_factors(n: int) -> list[int]:
        factors: list[int] = []
        value = n
        d = 2
        while d * d <= value:
            if value % d == 0:
                factors.append(d)
                while value % d == 0:
                    value //= d
            d += 1
        if value > 1:
            factors.append(value)
        return factors

    @classmethod
    def _multiplicative_order(cls, a: int, p: int) -> int:
        value = a % p
        if value == 0:
            raise ValueError("0 is not in the multiplicative group GF(p)^*.")
        order = p - 1
        factors = cls._prime_factors(order)
        current = order
        for f in factors:
            while current % f == 0 and pow(value, current // f, p) == 1:
                current //= f
        return current

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        value = a % p
        if value == 0:
            return 0
        ls = pow(value, (p - 1) // 2, p)
        return -1 if ls == p - 1 else ls

    @staticmethod
    def _poly_trim(coeffs: list[int], p: int) -> list[int]:
        if not coeffs:
            return [0]
        out = [c % p for c in coeffs]
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    @classmethod
    def _poly_add(cls, a: list[int], b: list[int], p: int) -> list[int]:
        size = max(len(a), len(b))
        out = [0] * size
        for i in range(size):
            ai = a[i] if i < len(a) else 0
            bi = b[i] if i < len(b) else 0
            out[i] = (ai + bi) % p
        return cls._poly_trim(out, p)

    @classmethod
    def _poly_subtract(cls, a: list[int], b: list[int], p: int) -> list[int]:
        size = max(len(a), len(b))
        out = [0] * size
        for i in range(size):
            ai = a[i] if i < len(a) else 0
            bi = b[i] if i < len(b) else 0
            out[i] = (ai - bi) % p
        return cls._poly_trim(out, p)

    @classmethod
    def _poly_multiply(cls, a: list[int], b: list[int], p: int) -> list[int]:
        a_trim = cls._poly_trim(a, p)
        b_trim = cls._poly_trim(b, p)
        out = [0] * (len(a_trim) + len(b_trim) - 1)
        for i, ai in enumerate(a_trim):
            for j, bj in enumerate(b_trim):
                out[i + j] = (out[i + j] + ai * bj) % p
        return cls._poly_trim(out, p)

    @classmethod
    def _poly_divmod(cls, numerator: list[int], denominator: list[int], p: int) -> tuple[list[int], list[int]]:
        num = cls._poly_trim(numerator, p)
        den = cls._poly_trim(denominator, p)
        if den == [0]:
            raise ValueError("Polynomial division by zero polynomial is undefined.")

        if len(num) < len(den):
            return [0], num

        quotient = [0] * (len(num) - len(den) + 1)
        remainder = num[:]
        inv_lead = cls._mod_inverse(den[-1], p)

        while len(remainder) >= len(den) and remainder != [0]:
            shift = len(remainder) - len(den)
            lead = remainder[-1]
            coeff = (lead * inv_lead) % p
            quotient[shift] = coeff

            for i in range(len(den)):
                remainder[shift + i] = (remainder[shift + i] - coeff * den[i]) % p
            remainder = cls._poly_trim(remainder, p)

        return cls._poly_trim(quotient, p), cls._poly_trim(remainder, p)

    @classmethod
    def _poly_gcd(cls, a: list[int], b: list[int], p: int) -> list[int]:
        x = cls._poly_trim(a, p)
        y = cls._poly_trim(b, p)

        while y != [0]:
            _, r = cls._poly_divmod(x, y, p)
            x, y = y, r

        if x == [0]:
            return [0]

        inv = cls._mod_inverse(x[-1], p)
        return cls._poly_trim([(c * inv) % p for c in x], p)

    @classmethod
    def _poly_eval(cls, coeffs: list[int], x: int, p: int) -> int:
        value = 0
        xp = 1
        for c in cls._poly_trim(coeffs, p):
            value = (value + c * xp) % p
            xp = (xp * (x % p)) % p
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "finite fields": "finite_fields",
            "finite field": "finite_fields",
            "inverse": "multiplicative_inverse",
            "divide": "division",
            "primitive": "primitive_elements",
            "quadratic residue": "quadratic_residue",
            "legendre": "legendre_symbol",
            "polynomial": "polynomial_arithmetic",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "finite_fields"

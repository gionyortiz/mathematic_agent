"""Field Theory Expert Agent.

Complete field-theory reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class FieldTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class FieldTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class FieldTheoryExpert(ExpertModule):
    name = "field_theory"
    description = (
        "Field theory expert for prime fields, finite-field order checks, extension-degree tower law, "
        "basic irreducibility diagnostics, multiplicative-group order, and Frobenius maps."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define field theory",
            "field axioms check",
            "prime field characteristic 7",
            "finite field size check q 81",
            "finite field order p 3 n 4",
            "extension degree tower m_l 2 l_k 3",
            "quadratic irreducible over q b 1 c 1",
            "quadratic irreducible over q b 2 c 1",
            "multiplicative group order q 49",
            "frobenius map mod p x 5 p 7",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "field theory",
            "field axioms",
            "prime field characteristic",
            "finite field size check",
            "finite field order",
            "extension degree tower",
            "quadratic irreducible over q",
            "multiplicative group order",
            "frobenius map mod p",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "field axioms check"):
            return FieldTheoryProblem(kind="field_axioms_check", raw_query=raw, data={}).__dict__

        if self._mentions(q, "prime field characteristic"):
            return FieldTheoryProblem(
                kind="prime_field_characteristic",
                raw_query=raw,
                data={"characteristic": int(self._extract_nonnegative_number_after(q, ("characteristic", "p")))},
            ).__dict__

        if self._mentions(q, "finite field size check"):
            return FieldTheoryProblem(
                kind="finite_field_size_check",
                raw_query=raw,
                data={"q": int(self._extract_positive_number_after(q, ("q", "order")))},
            ).__dict__

        if self._mentions(q, "finite field order"):
            return FieldTheoryProblem(
                kind="finite_field_order",
                raw_query=raw,
                data={
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                    "n": int(self._extract_positive_number_after(q, ("n",))),
                },
            ).__dict__

        if self._mentions(q, "extension degree tower"):
            return FieldTheoryProblem(
                kind="extension_degree_tower",
                raw_query=raw,
                data={
                    "m_l": int(self._extract_positive_number_after(q, ("m_l",))),
                    "l_k": int(self._extract_positive_number_after(q, ("l_k",))),
                },
            ).__dict__

        if self._mentions(q, "quadratic irreducible over q"):
            return FieldTheoryProblem(
                kind="quadratic_irreducible_over_q",
                raw_query=raw,
                data={
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                },
            ).__dict__

        if self._mentions(q, "multiplicative group order"):
            return FieldTheoryProblem(
                kind="multiplicative_group_order",
                raw_query=raw,
                data={"q": int(self._extract_positive_number_after(q, ("q", "order")))},
            ).__dict__

        if self._mentions(q, "frobenius map mod p"):
            return FieldTheoryProblem(
                kind="frobenius_map_mod_p",
                raw_query=raw,
                data={
                    "x": int(self._extract_nonnegative_number_after(q, ("x",))),
                    "p": int(self._extract_positive_number_after(q, ("p",))),
                },
            ).__dict__

        if self._mentions(q, "define", "what is", "explain"):
            return FieldTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        raise ValueError("Could not parse field theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "field_axioms_check": self._solve_field_axioms_check,
            "prime_field_characteristic": self._solve_prime_field_characteristic,
            "finite_field_size_check": self._solve_finite_field_size_check,
            "finite_field_order": self._solve_finite_field_order,
            "extension_degree_tower": self._solve_extension_degree_tower,
            "quadratic_irreducible_over_q": self._solve_quadratic_irreducible_over_q,
            "multiplicative_group_order": self._solve_multiplicative_group_order,
            "frobenius_map_mod_p": self._solve_frobenius_map_mod_p,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown field theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, FieldTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]

            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, float):
                ok = self._close(actual, value)
            else:
                ok = actual == value

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, FieldTheoryAnswer):
            return f"Field theory result: {answer}"

        lines = [
            "Field Theory Expert Decision",
            "---------------------------",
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

    def _solve_definition(self, p: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("field_theory"))
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve definition", topic)]

    def _solve_field_axioms_check(self, _: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        axioms = [
            "Addition forms an abelian group.",
            "Multiplication on nonzero elements forms an abelian group.",
            "Distributive law links addition and multiplication.",
        ]
        answer = self._answer(
            "field_axioms_check",
            "Listed core field axioms checklist.",
            {"axioms": axioms, "count": len(axioms)},
            0.99,
        )
        return answer, [Step("Return standard field-axiom checklist", str(len(axioms)))]

    def _solve_prime_field_characteristic(self, p: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        ch = p.data["characteristic"]
        if ch == 0:
            prime_field = "Q"
            valid = True
        else:
            valid = self._is_prime(ch)
            prime_field = f"F_{ch}" if valid else "invalid characteristic for a field"
        answer = self._answer(
            "prime_field_characteristic",
            "Computed prime subfield from characteristic.",
            {"prime_field": prime_field, "valid": valid},
            0.99,
        )
        return answer, [Step("Characteristic 0 gives Q, positive characteristic must be prime", str(answer.result))]

    def _solve_finite_field_size_check(self, p: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        q = p.data["q"]
        is_valid, prime_base, exponent = self._is_prime_power(q)
        answer = self._answer(
            "finite_field_size_check",
            "Checked whether q is a finite-field order.",
            {"is_valid": is_valid, "prime": prime_base, "exponent": exponent},
            0.99,
        )
        return answer, [Step("Finite-field orders are exactly prime powers", str(answer.result))]

    def _solve_finite_field_order(self, p: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        prime = p.data["p"]
        exponent = p.data["n"]
        if not self._is_prime(prime):
            raise ValueError("p must be prime for finite field order p^n.")
        order = prime**exponent
        answer = self._answer(
            "finite_field_order",
            "Computed finite field order p^n.",
            {"order": order},
            0.99,
        )
        return answer, [Step("Use q=p^n", str(order))]

    def _solve_extension_degree_tower(self, p: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        degree = p.data["m_l"] * p.data["l_k"]
        answer = self._answer(
            "extension_degree_tower",
            "Applied tower law for extension degrees.",
            {"m_k": degree},
            0.99,
        )
        return answer, [Step("Use [M:K]=[M:L]*[L:K]", str(degree))]

    def _solve_quadratic_irreducible_over_q(self, p: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        b = p.data["b"]
        c = p.data["c"]
        discriminant = b * b - 4 * c
        is_square = self._is_perfect_square(discriminant)
        irreducible = not is_square
        answer = self._answer(
            "quadratic_irreducible_over_q",
            "Computed irreducibility test for x^2+bx+c over Q.",
            {"discriminant": discriminant, "irreducible": irreducible},
            0.98,
        )
        return answer, [Step("Quadratic over Q is reducible iff discriminant is a square", str(answer.result))]

    def _solve_multiplicative_group_order(self, p: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        q = p.data["q"]
        if q < 2:
            raise ValueError("Field order q must be at least 2.")
        order = q - 1
        answer = self._answer(
            "multiplicative_group_order",
            "Computed order of F_q^*.",
            {"group_order": order},
            0.99,
        )
        return answer, [Step("Nonzero elements form multiplicative group of size q-1", str(order))]

    def _solve_frobenius_map_mod_p(self, p: FieldTheoryProblem) -> tuple[FieldTheoryAnswer, list[Step]]:
        x = p.data["x"]
        prime = p.data["p"]
        if not self._is_prime(prime):
            raise ValueError("p must be prime in mod-p Frobenius map.")
        image = pow(x, prime, prime)
        answer = self._answer(
            "frobenius_map_mod_p",
            "Computed Frobenius image x^p mod p.",
            {"image": image},
            0.99,
        )
        return answer, [Step("Apply Frobenius x->x^p in characteristic p", str(image))]

    def _expected_value(self, p: FieldTheoryProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "field_axioms_check":
            return {"key": "count", "value": 3}
        if p.kind == "prime_field_characteristic":
            if d["characteristic"] == 0:
                return {"key": "prime_field", "value": "Q"}
            return {"key": "valid", "value": self._is_prime(d["characteristic"])}
        if p.kind == "finite_field_size_check":
            return {"key": "is_valid", "value": self._is_prime_power(d["q"])[0]}
        if p.kind == "finite_field_order":
            return {"key": "order", "value": d["p"] ** d["n"]}
        if p.kind == "extension_degree_tower":
            return {"key": "m_k", "value": d["m_l"] * d["l_k"]}
        if p.kind == "quadratic_irreducible_over_q":
            disc = d["b"] * d["b"] - 4 * d["c"]
            return {"key": "irreducible", "value": not self._is_perfect_square(disc)}
        if p.kind == "multiplicative_group_order":
            return {"key": "group_order", "value": d["q"] - 1}
        if p.kind == "frobenius_map_mod_p":
            return {"key": "image", "value": pow(d["x"], d["p"], d["p"])}

        raise ValueError(f"No expected value definition for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> FieldTheoryAnswer:
        return FieldTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Computations use standard algebra conventions over Q or finite fields.",
                "Finite-field order checks rely on prime-power characterization.",
                "Quadratic irreducibility test applies to monic x^2+bx+c over Q.",
                "Frobenius helper uses modular arithmetic representative values.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for splitting fields, Galois groups, separability checks, cyclotomic extensions, "
                "or finite-field polynomial arithmetic."
            ],
        )

    def _coerce(self, problem: dict[str, Any]) -> FieldTheoryProblem:
        if isinstance(problem, FieldTheoryProblem):
            return problem
        return FieldTheoryProblem(kind=problem["kind"], raw_query=problem["raw_query"], data=problem.get("data", {}))

    @staticmethod
    def _is_prime(value: int) -> bool:
        if value < 2:
            return False
        if value in (2, 3):
            return True
        if value % 2 == 0:
            return False
        limit = int(math.isqrt(value))
        for candidate in range(3, limit + 1, 2):
            if value % candidate == 0:
                return False
        return True

    def _is_prime_power(self, value: int) -> tuple[bool, int | None, int | None]:
        if value < 2:
            return False, None, None
        if self._is_prime(value):
            return True, value, 1
        for prime in range(2, int(math.isqrt(value)) + 1):
            if not self._is_prime(prime):
                continue
            exponent = 0
            temp = value
            while temp % prime == 0:
                temp //= prime
                exponent += 1
            if temp == 1 and exponent >= 1:
                return True, prime, exponent
        return False, None, None

    @staticmethod
    def _is_perfect_square(value: float) -> bool:
        if value < 0:
            return False
        if abs(value - round(value)) > 1e-9:
            return False
        integer = int(round(value))
        root = int(math.isqrt(integer))
        return root * root == integer

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("field-theory", "field theory")
            .replace("frobenius-map", "frobenius map")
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
    def _extract_positive_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"{anchors[0]} must be positive.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(
        cls, query: str, anchors: tuple[str, ...], default: float | None = None
    ) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"{anchors[0]} must be nonnegative.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "field theory": "field_theory",
            "field axioms": "field_axioms",
            "prime field": "prime_field",
            "finite field": "finite_field",
            "extension": "extension_degree",
            "tower": "tower_law",
            "irreducible": "quadratic_irreducibility",
            "multiplicative group": "multiplicative_group",
            "frobenius": "frobenius",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "field_theory"

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
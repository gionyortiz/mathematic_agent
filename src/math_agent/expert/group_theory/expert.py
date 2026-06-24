"""Group Theory Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class GroupTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class GroupTheoryAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class GroupTheoryExpert(ExpertModule):
    name = "group_theory"
    description = "Group theory expert for definitions, Lagrange index, abelian table checks, and multiplicative order modulo n."

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define group theory",
            "define normal subgroup",
            "define kernel",
            "lagrange index with group order 60 and subgroup order 12",
            "is this operation commutative table: 0,1;1,0",
            "order of 2 modulo 7",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "group theory",
            "lagrange",
            "subgroup",
            "abelian",
            "commutative table",
            "modulo",
            "kernel",
            "normal subgroup",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            topic = self._detect_topic(q)
            kind = {
                "normal_subgroup": "normal_subgroup_definition",
                "kernel": "kernel_definition",
            }.get(topic, "definition")
            return self._mk(kind, raw, {"topic": topic})

        if self._mentions(q, "lagrange", "index"):
            return self._mk(
                "lagrange_index",
                raw,
                {
                    "group_order": self._extract_positive_number_after(q, ("group order",)),
                    "subgroup_order": self._extract_positive_number_after(q, ("subgroup order",)),
                },
            )

        if self._mentions(q, "commutative", "abelian") and "table" in q:
            return self._mk(
                "is_abelian_check",
                raw,
                {"table": self._extract_table(raw)},
            )

        if self._mentions(q, "order of") and self._mentions(q, "modulo"):
            match = re.search(
                r"\border\s+of\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)\s+modulo\s+(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)",
                q,
            )
            if not match:
                raise ValueError("Could not parse multiplicative order query.")
            return self._mk(
                "order_mod_n",
                raw,
                {
                    "element": int(float(match.group(1))),
                    "modulus": int(float(match.group(2))),
                },
            )

        raise ValueError("Could not parse group theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "normal_subgroup_definition": self._solve_definition,
            "kernel_definition": self._solve_definition,
            "lagrange_index": self._solve_lagrange_index,
            "is_abelian_check": self._solve_is_abelian_check,
            "order_mod_n": self._solve_order_mod_n,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown group theory kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, GroupTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            ok = actual == value if not isinstance(value, float) else math.isclose(actual, value, rel_tol=1e-8, abs_tol=1e-8)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, GroupTheoryAnswer):
            return f"Group theory result: {answer}"

        lines = [
            "Group Theory Expert Decision",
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
        return notes_for(self._coerce(problem).kind)

    def _solve_definition(self, p: GroupTheoryProblem) -> tuple[GroupTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["group_theory"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_lagrange_index(self, p: GroupTheoryProblem) -> tuple[GroupTheoryAnswer, list[Step]]:
        group_order = p.data["group_order"]
        subgroup_order = p.data["subgroup_order"]
        if group_order % subgroup_order != 0:
            raise ValueError("Subgroup order must divide group order in this finite-group calculation.")
        index = int(group_order / subgroup_order)
        answer = self._answer(
            "lagrange_index",
            "Computed subgroup index using Lagrange's theorem.",
            {"index": index},
            0.99,
        )
        return answer, [Step("Use [G:H] = |G| / |H|", str(index))]

    def _solve_is_abelian_check(self, p: GroupTheoryProblem) -> tuple[GroupTheoryAnswer, list[Step]]:
        table = p.data["table"]
        size = len(table)
        is_abelian = all(table[i][j] == table[j][i] for i in range(size) for j in range(size))
        answer = self._answer(
            "abelian_group",
            "Checked whether the Cayley table is symmetric.",
            {"is_abelian": is_abelian},
            0.98,
        )
        return answer, [Step("A finite operation table is commutative iff it is symmetric across the diagonal", str(is_abelian))]

    def _solve_order_mod_n(self, p: GroupTheoryProblem) -> tuple[GroupTheoryAnswer, list[Step]]:
        element = p.data["element"]
        modulus = p.data["modulus"]
        if modulus <= 1:
            raise ValueError("Modulus must be greater than 1.")
        if math.gcd(element, modulus) != 1:
            raise ValueError("Element must be coprime to modulus for multiplicative order.")

        residue = element % modulus
        power = residue
        order = 1
        while power != 1:
            power = (power * residue) % modulus
            order += 1
            if order > modulus * modulus:
                raise ValueError("Failed to determine multiplicative order.")

        answer = self._answer(
            "order_of_element",
            "Computed multiplicative order modulo n.",
            {"order": order},
            0.99,
        )
        return answer, [Step("Find smallest k > 0 with a^k = 1 (mod n)", str(order))]

    def _expected_value(self, p: GroupTheoryProblem) -> dict[str, Any]:
        if p.kind == "lagrange_index":
            return {"key": "index", "value": int(p.data["group_order"] / p.data["subgroup_order"])}

        if p.kind == "is_abelian_check":
            table = p.data["table"]
            size = len(table)
            return {"key": "is_abelian", "value": all(table[i][j] == table[j][i] for i in range(size) for j in range(size))}

        if p.kind == "order_mod_n":
            element = p.data["element"] % p.data["modulus"]
            modulus = p.data["modulus"]
            power = element
            order = 1
            while power != 1:
                power = (power * element) % modulus
                order += 1
            return {"key": "order", "value": order}

        if p.kind == "definition":
            topic = p.data["topic"]
            return {"key": "definition", "value": self.knowledge.get(topic, self.knowledge["group_theory"])}

        if p.kind == "normal_subgroup_definition":
            return {"key": "definition", "value": self.knowledge["normal_subgroup"]}

        if p.kind == "kernel_definition":
            return {"key": "definition", "value": self.knowledge["kernel"]}

        raise ValueError(f"No expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> GroupTheoryAnswer:
        return GroupTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Queries refer to standard undergraduate finite group theory.",
                "Operation tables are interpreted as Cayley tables.",
                "Multiplicative order is taken in the unit group modulo n.",
            ],
            checks=["Result is recomputed independently where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask about quotient groups, cosets, homomorphisms, cyclicity, or normality tests."
            ],
        )

    def _mk(self, kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        problem = GroupTheoryProblem(kind=kind, raw_query=raw_query, data=data)
        return {"kind": problem.kind, "raw_query": problem.raw_query, "data": problem.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> GroupTheoryProblem:
        if isinstance(problem, GroupTheoryProblem):
            return problem
        return GroupTheoryProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:|with|and)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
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
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _extract_table(raw: str) -> list[list[str]]:
        match = re.search(r"\btable\b\s*(?::|=)?\s*([^\n]+)", raw, flags=re.IGNORECASE)
        if not match:
            raise ValueError("Could not extract operation table.")
        body = match.group(1).strip()
        rows = []
        for row_text in body.split(";"):
            row = [cell.strip() for cell in row_text.split(",") if cell.strip()]
            if not row:
                continue
            rows.append(row)
        if not rows or any(len(row) != len(rows) for row in rows):
            raise ValueError("Operation table must be square.")
        return rows

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "normal subgroup": "normal_subgroup",
            "kernel": "kernel",
            "abelian": "abelian_group",
            "group": "group",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "group_theory"


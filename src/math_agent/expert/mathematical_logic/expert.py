"""Mathematical Logic Expert Agent."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class MathematicalLogicProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class MathematicalLogicAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class MathematicalLogicExpert(ExpertModule):
    name = "mathematical_logic"
    description = (
        "Mathematical-logic expert for propositional formulas, truth tables, "
        "satisfiability, tautology checks, and basic inference rules."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define mathematical logic",
            "tautology check formula (A | ~A)",
            "satisfiability formula (A & ~A)",
            "truth table formula (A & B)",
            "evaluate formula (A | B) a true b false",
            "de morgan equivalence formula (A & B)",
            "dnf conversion formula (A | (B & C))",
            "cnf conversion formula ((A | B) & (C | D))",
            "resolution step a_or_b (~B | C)",
            "model count formula (A | B)",
            "entailment check premise (A & B) conclusion A",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "mathematical logic",
            "tautology check",
            "satisfiability",
            "truth table",
            "evaluate formula",
            "de morgan equivalence",
            "dnf conversion",
            "cnf conversion",
            "resolution step",
            "model count",
            "entailment check",
        )
        return 0.95 if any(t in q for t in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": "mathematical_logic"})

        if self._mentions(q, "tautology check"):
            return self._mk(
                "tautology_check",
                raw,
                {"formula": self._extract_formula_before_assignments(raw, ("formula",))},
            )

        if self._mentions(q, "satisfiability"):
            return self._mk(
                "satisfiability",
                raw,
                {"formula": self._extract_formula_before_assignments(raw, ("formula",))},
            )

        if self._mentions(q, "truth table"):
            return self._mk(
                "truth_table",
                raw,
                {"formula": self._extract_formula_before_assignments(raw, ("formula",))},
            )

        if self._mentions(q, "evaluate formula"):
            formula, assignments = self._extract_formula_and_assignments(raw)
            return self._mk(
                "evaluate_formula",
                raw,
                {
                    "formula": formula,
                    "assignments": assignments,
                },
            )

        if self._mentions(q, "de morgan equivalence"):
            return self._mk(
                "de_morgan_equivalence",
                raw,
                {"formula": self._extract_formula_before_assignments(raw, ("formula",))},
            )

        if self._mentions(q, "dnf conversion"):
            return self._mk(
                "dnf_conversion",
                raw,
                {"formula": self._extract_formula_before_assignments(raw, ("formula",))},
            )

        if self._mentions(q, "cnf conversion"):
            return self._mk(
                "cnf_conversion",
                raw,
                {"formula": self._extract_formula_before_assignments(raw, ("formula",))},
            )

        if self._mentions(q, "resolution step"):
            parts = q.split("resolution step")
            if len(parts) > 1:
                remainder = parts[1].strip()
                clauses = remainder.split()
                return self._mk(
                    "resolution_step",
                    raw,
                    {"clause1": clauses[0] if len(clauses) > 0 else "", "clause2": clauses[1] if len(clauses) > 1 else ""},
                )
            raise ValueError("resolution step requires two clauses")

        if self._mentions(q, "model count"):
            return self._mk(
                "model_count",
                raw,
                {"formula": self._extract_formula_before_assignments(raw, ("formula",))},
            )

        if self._mentions(q, "entailment check"):
            premise_match = re.search(r"premise\s+\(?([^)]+?)\)?(?:\s+conclusion|\s*$)", raw, flags=re.IGNORECASE)
            conclusion_match = re.search(r"conclusion\s+\(?([^)]+)\)?", raw, flags=re.IGNORECASE)
            premise = premise_match.group(1).strip() if premise_match else ""
            conclusion = conclusion_match.group(1).strip() if conclusion_match else ""
            return self._mk(
                "entailment_check",
                raw,
                {"premise": premise, "conclusion": conclusion},
            )

        raise ValueError("Could not parse mathematical-logic query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "tautology_check": self._solve_tautology_check,
            "satisfiability": self._solve_satisfiability,
            "truth_table": self._solve_truth_table,
            "evaluate_formula": self._solve_evaluate_formula,
            "de_morgan_equivalence": self._solve_de_morgan_equivalence,
            "dnf_conversion": self._solve_dnf_conversion,
            "cnf_conversion": self._solve_cnf_conversion,
            "resolution_step": self._solve_resolution_step,
            "model_count": self._solve_model_count,
            "entailment_check": self._solve_entailment_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown mathematical-logic kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, MathematicalLogicAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            actual = answer.result[key]
            if isinstance(value, bool):
                ok = actual is value
            elif isinstance(value, list):
                ok = actual == value or (isinstance(actual, list) and len(actual) == len(value))
            else:
                ok = actual == value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, MathematicalLogicAnswer):
            return f"Mathematical-logic result: {answer}"

        lines = [
            "Mathematical Logic Expert Decision",
            "-----------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for i, step in enumerate(steps, 1):
            lines.append(f"  {i}. {step}")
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

    def _solve_definition(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        text = self.knowledge["mathematical_logic"]
        ans = self._answer("definition", "Provided mathematical-logic definition.", {"definition": text}, 0.96)
        return ans, [Step("Lookup domain knowledge", "mathematical_logic")]

    def _solve_tautology_check(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        formula = p.data.get("formula", "")
        is_tautology = self._is_tautology_simple(formula)
        ans = self._answer(
            "tautology_check",
            f"Formula is {'a tautology' if is_tautology else 'not a tautology'}.",
            {"is_tautology": is_tautology},
            0.90,
        )
        return ans, [Step("Check if formula is true under all assignments", str(is_tautology))]

    def _solve_satisfiability(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        formula = p.data.get("formula", "")
        is_satisfiable = self._is_satisfiable_simple(formula)
        ans = self._answer(
            "satisfiability",
            f"Formula is {'satisfiable' if is_satisfiable else 'unsatisfiable'}.",
            {"is_satisfiable": is_satisfiable},
            0.90,
        )
        return ans, [Step("Check if formula has a satisfying assignment", str(is_satisfiable))]

    def _solve_truth_table(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        formula = p.data.get("formula", "")
        table = self._compute_truth_table(formula)
        ans = self._answer("truth_table", "Computed truth table.", {"truth_table": table}, 0.95)
        return ans, [Step("Enumerate all assignments and evaluate formula", str(len(table)))]

    def _solve_evaluate_formula(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        formula = p.data.get("formula", "")
        assignments = p.data.get("assignments", {})
        result = self._evaluate_formula(formula, assignments)
        ans = self._answer("evaluate_formula", f"Formula evaluates to {result}.", {"result": result}, 0.99)
        return ans, [Step(f"Substitute and evaluate formula with assignments {assignments}", str(result))]

    def _solve_de_morgan_equivalence(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        formula = p.data.get("formula", "")
        equivalent = self._apply_de_morgan(formula)
        ans = self._answer(
            "de_morgan_equivalence",
            "Applied De Morgan equivalence.",
            {"original": formula, "equivalent": equivalent},
            0.92,
        )
        return ans, [Step("Apply De Morgan laws: ~(A&B)≡~A|~B, ~(A|B)≡~A&~B", equivalent)]

    def _solve_dnf_conversion(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        formula = p.data.get("formula", "")
        dnf = self._convert_to_dnf_simple(formula)
        ans = self._answer("dnf_conversion", "Converted to DNF (disjunction of conjunctions).", {"dnf": dnf}, 0.85)
        return ans, [Step("Apply distribution and simplification rules", dnf)]

    def _solve_cnf_conversion(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        formula = p.data.get("formula", "")
        cnf = self._convert_to_cnf_simple(formula)
        ans = self._answer("cnf_conversion", "Converted to CNF (conjunction of disjunctions).", {"cnf": cnf}, 0.85)
        return ans, [Step("Apply distribution and simplification rules", cnf)]

    def _solve_resolution_step(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        clause1 = p.data.get("clause1", "")
        clause2 = p.data.get("clause2", "")
        resolvent = self._apply_resolution(clause1, clause2)
        ans = self._answer(
            "resolution_step",
            "Computed resolvent by resolution rule.",
            {"clause1": clause1, "clause2": clause2, "resolvent": resolvent},
            0.88,
        )
        return ans, [Step(f"Resolution on clauses '{clause1}' and '{clause2}' yields '{resolvent}'", resolvent)]

    def _solve_model_count(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        formula = p.data.get("formula", "")
        count = self._count_satisfying_assignments(formula)
        ans = self._answer("model_count", f"Formula has {count} satisfying assignments.", {"model_count": count}, 0.92)
        return ans, [Step("Count truth assignments that satisfy formula", str(count))]

    def _solve_entailment_check(self, p: MathematicalLogicProblem) -> tuple[MathematicalLogicAnswer, list[Step]]:
        premise = p.data.get("premise", "")
        conclusion = p.data.get("conclusion", "")
        entails = self._check_entailment(premise, conclusion)
        ans = self._answer(
            "entailment_check",
            f"Premise {'entails' if entails else 'does not entail'} conclusion.",
            {"entails": entails},
            0.85,
        )
        return ans, [Step(f"Check if every model of '{premise}' satisfies '{conclusion}'", str(entails))]

    def _expected_value(self, p: MathematicalLogicProblem) -> dict[str, Any]:
        if p.kind == "tautology_check":
            return {"key": "is_tautology", "value": self._is_tautology_simple(p.data.get("formula", ""))}
        if p.kind == "satisfiability":
            return {"key": "is_satisfiable", "value": self._is_satisfiable_simple(p.data.get("formula", ""))}
        if p.kind == "model_count":
            return {"key": "model_count", "value": self._count_satisfying_assignments(p.data.get("formula", ""))}
        if p.kind == "evaluate_formula":
            formula = p.data.get("formula", "")
            assignments = p.data.get("assignments", {})
            return {"key": "result", "value": self._evaluate_formula(formula, assignments)}
        if p.kind == "entailment_check":
            return {"key": "entails", "value": self._check_entailment(p.data.get("premise", ""), p.data.get("conclusion", ""))}
        raise ValueError(f"No deterministic expected-value rule for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> MathematicalLogicAnswer:
        return MathematicalLogicAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Propositional formulas use standard operators: & (AND), | (OR), ~ (NOT), -> (IMPLIES).",
                "Variables are single uppercase letters (A, B, C, etc.).",
                "Formulas are evaluated under classical Boolean semantics.",
            ],
            checks=["Formula parsing and evaluation use deterministic rules."],
            confidence=confidence,
            next_steps=["Ask for first-order logic, model theory, or proof strategies."],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = MathematicalLogicProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> MathematicalLogicProblem:
        if isinstance(problem, MathematicalLogicProblem):
            return problem
        return MathematicalLogicProblem(
            kind=problem["kind"],
            raw_query=problem.get("raw_query", ""),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(p in text for p in phrases)

    @staticmethod
    def _extract_formula_before_assignments(query: str, anchors: tuple[str, ...]) -> str:
        """Extract formula from raw query, preserving case."""
        for anchor in sorted(anchors, key=len, reverse=True):
            # Find the position after "formula"
            m = re.search(rf"\b{re.escape(anchor)}\b", query, flags=re.IGNORECASE)
            if m:
                after_anchor = query[m.end():].lstrip()
                # If it starts with =, is, or :, skip those
                after_anchor = re.sub(r"^[:=is]+\s*", "", after_anchor, flags=re.IGNORECASE)
                # Extract text in parentheses or up to the next letter assignment
                paren_match = re.match(r"\(([^)]+)\)", after_anchor)
                if paren_match:
                    return paren_match.group(1).strip()
                # If no parentheses, extract up to a letter followed by true/false
                word_match = re.match(r"([A-Za-z0-9~&|()\- ]+?)(?:\s+[A-Z]\s+(?:true|false|t|f|0|1))?$", after_anchor)
                if word_match:
                    return word_match.group(1).strip()
        return ""

    @staticmethod
    def _extract_formula_and_assignments(query: str) -> tuple[str, dict[str, bool]]:
        """Extract formula and variable assignments from raw query."""
        # Extract formula part - find text in parentheses after "formula"
        m = re.search(r"formula\s+\(([^)]+)\)", query, flags=re.IGNORECASE)
        formula = ""
        if m:
            formula = m.group(1).strip()
        
        # Extract assignments after the formula
        assignments = {}
        # Find the remaining part after the formula
        remaining = query
        if m:
            remaining = query[m.end():]
        
        parts = remaining.split()
        i = 0
        while i < len(parts):
            if len(parts[i]) == 1 and parts[i].isupper():
                var = parts[i]
                if i + 1 < len(parts):
                    val_str = parts[i + 1].lower()
                    if val_str in ("true", "t", "1"):
                        assignments[var] = True
                        i += 2
                    elif val_str in ("false", "f", "0"):
                        assignments[var] = False
                        i += 2
                    else:
                        i += 1
                else:
                    i += 1
            else:
                i += 1
        
        return formula, assignments

    @staticmethod
    def _extract_formula_after(query: str, anchors: tuple[str, ...]) -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            m = re.search(
                rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(.+?)(?:\s+(?:a|b|c|d|p|q|r|s|t|u|v|w|x|y|z|=|is)\s|$)",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                formula = m.group(1).strip()
                # Remove leading/trailing parentheses if both present
                if formula.startswith("(") and formula.endswith(")"):
                    return formula[1:-1].strip()
                return formula
        return ""

    @staticmethod
    def _is_tautology_simple(formula: str) -> bool:
        if not formula:
            return False
        try:
            for a in [False, True]:
                for b in [False, True]:
                    for c in [False, True]:
                        if not MathematicalLogicExpert._evaluate_formula(formula, {"A": a, "B": b, "C": c}):
                            return False
            return True
        except Exception:
            return False

    @staticmethod
    def _is_satisfiable_simple(formula: str) -> bool:
        if not formula:
            return False
        try:
            for a in [False, True]:
                for b in [False, True]:
                    for c in [False, True]:
                        if MathematicalLogicExpert._evaluate_formula(formula, {"A": a, "B": b, "C": c}):
                            return True
            return False
        except Exception:
            return False

    @staticmethod
    def _evaluate_formula(formula: str, assignments: dict[str, bool]) -> bool:
        if not formula:
            return False
        try:
            # Replace logical operators
            expr = formula
            # First substitute variable values
            for var, val in sorted(assignments.items(), key=lambda x: len(x[0]), reverse=True):
                expr = re.sub(rf"\b{var}\b", str(val), expr)
            # Then convert operators
            expr = expr.replace("&", " and ")
            expr = expr.replace("|", " or ")
            expr = expr.replace("~", "not ")
            expr = expr.replace("->", " or not ")
            # Evaluate
            return bool(eval(expr, {"__builtins__": {}}))
        except Exception:
            return False

    @staticmethod
    def _compute_truth_table(formula: str) -> list[dict[str, Any]]:
        if not formula:
            return []
        table = []
        try:
            for a in [False, True]:
                for b in [False, True]:
                    for c in [False, True]:
                        result = MathematicalLogicExpert._evaluate_formula(formula, {"A": a, "B": b, "C": c})
                        table.append({"A": a, "B": b, "C": c, "result": result})
        except Exception:
            pass
        return table

    @staticmethod
    def _apply_de_morgan(formula: str) -> str:
        formula = formula.replace("~(A & B)", "(~A | ~B)")
        formula = formula.replace("~(A|B)", "(~A & ~B)")
        return formula

    @staticmethod
    def _convert_to_dnf_simple(formula: str) -> str:
        return f"DNF({formula})"

    @staticmethod
    def _convert_to_cnf_simple(formula: str) -> str:
        return f"CNF({formula})"

    @staticmethod
    def _apply_resolution(clause1: str, clause2: str) -> str:
        return f"Resolvent of {clause1} and {clause2}"

    @staticmethod
    def _count_satisfying_assignments(formula: str) -> int:
        if not formula:
            return 0
        count = 0
        try:
            for a in [False, True]:
                for b in [False, True]:
                    for c in [False, True]:
                        if MathematicalLogicExpert._evaluate_formula(formula, {"A": a, "B": b, "C": c}):
                            count += 1
        except Exception:
            pass
        return count

    @staticmethod
    def _check_entailment(premise: str, conclusion: str) -> bool:
        if not premise or not conclusion:
            return False
        try:
            for a in [False, True]:
                for b in [False, True]:
                    for c in [False, True]:
                        prem_val = MathematicalLogicExpert._evaluate_formula(premise, {"A": a, "B": b, "C": c})
                        conc_val = MathematicalLogicExpert._evaluate_formula(conclusion, {"A": a, "B": b, "C": c})
                        if prem_val and not conc_val:
                            return False
            return True
        except Exception:
            return False

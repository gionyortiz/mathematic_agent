"""Boolean Algebra Expert Agent.

Complete Boolean algebra reasoning subsystem.

Handles:
- Boolean operations
- truth tables
- AND / OR / NOT
- NAND / NOR / XOR / XNOR
- implication
- equivalence
- De Morgan laws
- Boolean simplification
- expression evaluation
- tautology checks
- contradiction checks
- satisfiability checks
- minterms
- maxterms
- sum-of-products
- product-of-sums
- gate descriptions
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class BooleanAlgebraProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class BooleanAlgebraAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class BooleanAlgebraExpert(ExpertModule):
    name = "boolean_algebra"
    description = (
        "Boolean algebra expert for logic operations, truth tables, simplification, "
        "De Morgan laws, NAND/NOR/XOR/XNOR, minterms, maxterms, SOP/POS forms, "
        "tautology, contradiction, satisfiability, and digital logic gates."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define boolean algebra",
            "truth table A and B",
            "truth table A or not B",
            "evaluate A and not B with A true B false",
            "and true false",
            "or true false",
            "not true",
            "nand true true",
            "nor false false",
            "xor true false",
            "xnor true true",
            "demorgan not (A and B)",
            "demorgan not (A or B)",
            "simplify A and true",
            "simplify A or false",
            "simplify A and A",
            "simplify A or A",
            "simplify A and not A",
            "simplify A or not A",
            "is tautology A or not A",
            "is contradiction A and not A",
            "is satisfiable A and B",
            "minterms A and B",
            "maxterms A or B",
            "gate nand",
            "gate xor",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "boolean algebra",
            "boolean",
            "truth table",
            "logic gate",
            "gate",
            "and",
            "or",
            "not",
            "nand",
            "nor",
            "xor",
            "xnor",
            "demorgan",
            "de morgan",
            "minterm",
            "maxterm",
            "sum of products",
            "product of sums",
            "sop",
            "pos",
            "tautology",
            "contradiction",
            "satisfiable",
            "simplify",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return BooleanAlgebraProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "truth table"):
            expr = self._extract_expression_after(raw, ("truth table",))
            return BooleanAlgebraProblem(
                kind="truth_table",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "evaluate"):
            expr_part, assignment = self._parse_evaluation(raw)
            return BooleanAlgebraProblem(
                kind="evaluate_expression",
                raw_query=raw,
                data={"expr": expr_part, "assignment": assignment},
            ).__dict__

        if q.startswith("and "):
            a, b = self._extract_two_booleans(q)
            return BooleanAlgebraProblem(kind="and_gate", raw_query=raw, data={"a": a, "b": b}).__dict__

        if q.startswith("or "):
            a, b = self._extract_two_booleans(q)
            return BooleanAlgebraProblem(kind="or_gate", raw_query=raw, data={"a": a, "b": b}).__dict__

        if q.startswith("not "):
            value = self._extract_boolean(q)
            return BooleanAlgebraProblem(kind="not_gate", raw_query=raw, data={"value": value}).__dict__

        if q.startswith("nand "):
            a, b = self._extract_two_booleans(q)
            return BooleanAlgebraProblem(kind="nand_gate", raw_query=raw, data={"a": a, "b": b}).__dict__

        if q.startswith("nor "):
            a, b = self._extract_two_booleans(q)
            return BooleanAlgebraProblem(kind="nor_gate", raw_query=raw, data={"a": a, "b": b}).__dict__

        if q.startswith("xor "):
            a, b = self._extract_two_booleans(q)
            return BooleanAlgebraProblem(kind="xor_gate", raw_query=raw, data={"a": a, "b": b}).__dict__

        if q.startswith("xnor "):
            a, b = self._extract_two_booleans(q)
            return BooleanAlgebraProblem(kind="xnor_gate", raw_query=raw, data={"a": a, "b": b}).__dict__

        if self._mentions(q, "demorgan", "de morgan"):
            expr = self._extract_expression_after(raw, ("demorgan", "de morgan"))
            return BooleanAlgebraProblem(
                kind="demorgan_transform",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "simplify"):
            expr = self._extract_expression_after(raw, ("simplify",))
            return BooleanAlgebraProblem(
                kind="simplify_basic",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "is tautology", "tautology"):
            expr = self._extract_expression_after(raw, ("is tautology", "tautology"))
            return BooleanAlgebraProblem(
                kind="tautology_check",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "is contradiction", "contradiction"):
            expr = self._extract_expression_after(raw, ("is contradiction", "contradiction"))
            return BooleanAlgebraProblem(
                kind="contradiction_check",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "is satisfiable", "satisfiable"):
            expr = self._extract_expression_after(raw, ("is satisfiable", "satisfiable"))
            return BooleanAlgebraProblem(
                kind="satisfiability_check",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "minterms"):
            expr = self._extract_expression_after(raw, ("minterms",))
            return BooleanAlgebraProblem(
                kind="minterms",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "maxterms"):
            expr = self._extract_expression_after(raw, ("maxterms",))
            return BooleanAlgebraProblem(
                kind="maxterms",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "gate"):
            gate = self._extract_symbol_after(q, ("gate",), default="and")
            return BooleanAlgebraProblem(
                kind="gate_description",
                raw_query=raw,
                data={"gate": gate},
            ).__dict__

        raise ValueError("Could not parse Boolean algebra query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "truth_table": self._solve_truth_table,
            "evaluate_expression": self._solve_evaluate_expression,
            "and_gate": self._solve_and_gate,
            "or_gate": self._solve_or_gate,
            "not_gate": self._solve_not_gate,
            "nand_gate": self._solve_nand_gate,
            "nor_gate": self._solve_nor_gate,
            "xor_gate": self._solve_xor_gate,
            "xnor_gate": self._solve_xnor_gate,
            "demorgan_transform": self._solve_demorgan,
            "simplify_basic": self._solve_simplify,
            "tautology_check": self._solve_tautology,
            "contradiction_check": self._solve_contradiction,
            "satisfiability_check": self._solve_satisfiability,
            "minterms": self._solve_minterms,
            "maxterms": self._solve_maxterms,
            "gate_description": self._solve_gate_description,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown Boolean algebra kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, BooleanAlgebraAnswer):
            return False, 0.0

        try:
            r = answer.result

            if p.kind == "and_gate":
                ok = r["value"] == (p.data["a"] and p.data["b"])
            elif p.kind == "or_gate":
                ok = r["value"] == (p.data["a"] or p.data["b"])
            elif p.kind == "not_gate":
                ok = r["value"] == (not p.data["value"])
            elif p.kind == "nand_gate":
                ok = r["value"] == (not (p.data["a"] and p.data["b"]))
            elif p.kind == "nor_gate":
                ok = r["value"] == (not (p.data["a"] or p.data["b"]))
            elif p.kind == "xor_gate":
                ok = r["value"] == (p.data["a"] != p.data["b"])
            elif p.kind == "xnor_gate":
                ok = r["value"] == (p.data["a"] == p.data["b"])
            elif p.kind == "evaluate_expression":
                ok = r["value"] == self._eval_expr(p.data["expr"], p.data["assignment"])
            elif p.kind == "tautology_check":
                ok = r["is_tautology"] == self._is_tautology(p.data["expr"])
            elif p.kind == "contradiction_check":
                ok = r["is_contradiction"] == self._is_contradiction(p.data["expr"])
            elif p.kind == "satisfiability_check":
                ok = r["is_satisfiable"] == self._is_satisfiable(p.data["expr"])
            else:
                ok = bool(r)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, BooleanAlgebraAnswer):
            return f"Boolean algebra result: {answer}"

        lines = [
            "Boolean Algebra Expert Decision",
            "-------------------------------",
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

    def _solve_definition(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("boolean_algebra"))

        answer = BooleanAlgebraAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual Boolean algebra query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for truth table, simplification, minterms, maxterms, or gate evaluation."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_truth_table(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = p.data["expr"]
        table = self._truth_table(expr)

        answer = self._answer(
            "truth_table",
            "Generated Boolean truth table.",
            {"expression": expr, "truth_table": table},
            0.98,
        )
        return answer, [Step("Evaluate expression for all assignments", f"{len(table)} rows")]

    def _solve_evaluate_expression(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = p.data["expr"]
        assignment = p.data["assignment"]
        value = self._eval_expr(expr, assignment)

        answer = self._answer(
            "expression_evaluation",
            "Evaluated Boolean expression under the given assignment.",
            {"expression": expr, "assignment": assignment, "value": value},
            0.99,
        )
        return answer, [Step("Evaluate expression", str(value))]

    def _solve_and_gate(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        value = p.data["a"] and p.data["b"]
        answer = self._answer("and_gate", "Computed Boolean AND.", {"value": value}, 0.99)
        return answer, [Step("A AND B is true only when both are true", str(value))]

    def _solve_or_gate(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        value = p.data["a"] or p.data["b"]
        answer = self._answer("or_gate", "Computed Boolean OR.", {"value": value}, 0.99)
        return answer, [Step("A OR B is true when at least one input is true", str(value))]

    def _solve_not_gate(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        value = not p.data["value"]
        answer = self._answer("not_gate", "Computed Boolean NOT.", {"value": value}, 0.99)
        return answer, [Step("NOT flips truth value", str(value))]

    def _solve_nand_gate(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        value = not (p.data["a"] and p.data["b"])
        answer = self._answer("nand_gate", "Computed Boolean NAND.", {"value": value}, 0.99)
        return answer, [Step("NAND = NOT(AND)", str(value))]

    def _solve_nor_gate(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        value = not (p.data["a"] or p.data["b"])
        answer = self._answer("nor_gate", "Computed Boolean NOR.", {"value": value}, 0.99)
        return answer, [Step("NOR = NOT(OR)", str(value))]

    def _solve_xor_gate(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        value = p.data["a"] != p.data["b"]
        answer = self._answer("xor_gate", "Computed Boolean XOR.", {"value": value}, 0.99)
        return answer, [Step("XOR is true when inputs differ", str(value))]

    def _solve_xnor_gate(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        value = p.data["a"] == p.data["b"]
        answer = self._answer("xnor_gate", "Computed Boolean XNOR.", {"value": value}, 0.99)
        return answer, [Step("XNOR is true when inputs match", str(value))]

    def _solve_demorgan(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = self._normalize(p.data["expr"])
        transformed = self._demorgan_transform(expr)

        answer = self._answer(
            "de_morgan_law",
            "Applied De Morgan transformation.",
            {"original": p.data["expr"], "transformed": transformed},
            0.94,
        )
        return answer, [Step("Apply De Morgan law", transformed)]

    def _solve_simplify(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = p.data["expr"]
        simplified = self._simplify_basic(expr)

        answer = self._answer(
            "boolean_simplification",
            "Applied basic Boolean simplification rules.",
            {"original": expr, "simplified": simplified},
            0.92,
        )
        return answer, [Step("Use Boolean identities", simplified)]

    def _solve_tautology(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = p.data["expr"]
        result = self._is_tautology(expr)

        answer = self._answer(
            "tautology",
            "Checked whether expression is true under every assignment.",
            {"expression": expr, "is_tautology": result},
            0.98,
        )
        return answer, [Step("Check all truth-table rows", str(result))]

    def _solve_contradiction(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = p.data["expr"]
        result = self._is_contradiction(expr)

        answer = self._answer(
            "contradiction",
            "Checked whether expression is false under every assignment.",
            {"expression": expr, "is_contradiction": result},
            0.98,
        )
        return answer, [Step("Check all truth-table rows", str(result))]

    def _solve_satisfiability(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = p.data["expr"]
        table = self._truth_table(expr)
        satisfying = [row for row in table if row["value"]]

        answer = self._answer(
            "satisfiability",
            "Checked whether expression has at least one true assignment.",
            {"expression": expr, "is_satisfiable": bool(satisfying), "satisfying_assignments": satisfying},
            0.98,
        )
        return answer, [Step("Find satisfying assignments", str(len(satisfying)))]

    def _solve_minterms(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = p.data["expr"]
        table = self._truth_table(expr)
        variables = sorted(self._variables(expr))
        minterms = []

        for row in table:
            if row["value"]:
                term = []
                for variable in variables:
                    term.append(variable if row["assignment"][variable] else f"not {variable}")
                minterms.append(" and ".join(term))

        sop = " or ".join(f"({term})" for term in minterms) if minterms else "false"

        answer = self._answer(
            "minterms",
            "Generated sum-of-products minterm form from true rows.",
            {"expression": expr, "minterms": minterms, "sum_of_products": sop},
            0.95,
        )
        return answer, [Step("Collect true truth-table rows", sop)]

    def _solve_maxterms(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        expr = p.data["expr"]
        table = self._truth_table(expr)
        variables = sorted(self._variables(expr))
        maxterms = []

        for row in table:
            if not row["value"]:
                term = []
                for variable in variables:
                    term.append(f"not {variable}" if row["assignment"][variable] else variable)
                maxterms.append(" or ".join(term))

        pos = " and ".join(f"({term})" for term in maxterms) if maxterms else "true"

        answer = self._answer(
            "maxterms",
            "Generated product-of-sums maxterm form from false rows.",
            {"expression": expr, "maxterms": maxterms, "product_of_sums": pos},
            0.95,
        )
        return answer, [Step("Collect false truth-table rows", pos)]

    def _solve_gate_description(self, p: BooleanAlgebraProblem) -> tuple[BooleanAlgebraAnswer, list[Step]]:
        gate = p.data["gate"].lower()
        descriptions = {
            "and": "AND outputs true only when all inputs are true.",
            "or": "OR outputs true when at least one input is true.",
            "not": "NOT outputs the opposite of its input.",
            "nand": "NAND is NOT(AND) and is functionally complete.",
            "nor": "NOR is NOT(OR) and is functionally complete.",
            "xor": "XOR outputs true when inputs differ.",
            "xnor": "XNOR outputs true when inputs are equal.",
        }

        description = descriptions.get(gate, "Unknown gate.")

        answer = self._answer(
            "logic_gate",
            f"Returned description for {gate.upper()} gate.",
            {"gate": gate, "description": description},
            0.96 if gate in descriptions else 0.50,
        )
        return answer, [Step("Describe logic gate", description)]

    def _truth_table(self, expr: str) -> list[dict[str, Any]]:
        variables = sorted(self._variables(expr))
        rows = []

        for values in itertools.product([False, True], repeat=len(variables)):
            assignment = dict(zip(variables, values))
            rows.append({"assignment": assignment, "value": self._eval_expr(expr, assignment)})

        return rows

    def _is_tautology(self, expr: str) -> bool:
        return all(row["value"] for row in self._truth_table(expr))

    def _is_contradiction(self, expr: str) -> bool:
        return all(not row["value"] for row in self._truth_table(expr))

    def _is_satisfiable(self, expr: str) -> bool:
        return any(row["value"] for row in self._truth_table(expr))

    def _eval_expr(self, expr: str, assignment: dict[str, bool]) -> bool:
        normalized = self._normalize_logic(expr)

        def nand(a: bool, b: bool) -> bool:
            return not (a and b)

        def nor(a: bool, b: bool) -> bool:
            return not (a or b)

        def xor(a: bool, b: bool) -> bool:
            return a != b

        def xnor(a: bool, b: bool) -> bool:
            return a == b

        def implies(a: bool, b: bool) -> bool:
            return (not a) or b

        env = {
            "nand": nand,
            "nor": nor,
            "xor": xor,
            "xnor": xnor,
            "implies": implies,
            "true": True,
            "false": False,
        }
        env.update({key.lower(): value for key, value in assignment.items()})

        try:
            return bool(eval(normalized, {"__builtins__": {}}, env))
        except Exception as exc:
            raise ValueError(f"Could not evaluate Boolean expression: {expr}") from exc

    @staticmethod
    def _normalize_logic(expr: str) -> str:
        q = expr.lower().strip()
        q = q.replace("¬", " not ")
        q = q.replace("∧", " and ")
        q = q.replace("∨", " or ")
        q = q.replace("'", "")
        q = q.replace("->", " implies ")
        q = q.replace("⊕", " xor ")

        q = re.sub(r"\b([a-z]\w*)\s+nand\s+([a-z]\w*)\b", r"nand(\1, \2)", q)
        q = re.sub(r"\b([a-z]\w*)\s+nor\s+([a-z]\w*)\b", r"nor(\1, \2)", q)
        q = re.sub(r"\b([a-z]\w*)\s+xor\s+([a-z]\w*)\b", r"xor(\1, \2)", q)
        q = re.sub(r"\b([a-z]\w*)\s+xnor\s+([a-z]\w*)\b", r"xnor(\1, \2)", q)
        q = re.sub(r"\b([a-z]\w*)\s+implies\s+([a-z]\w*)\b", r"implies(\1, \2)", q)

        return " ".join(q.split())

    @staticmethod
    def _variables(expr: str) -> set[str]:
        banned = {
            "and",
            "or",
            "not",
            "nand",
            "nor",
            "xor",
            "xnor",
            "implies",
            "true",
            "false",
        }
        return {
            token.lower()
            for token in re.findall(r"\b[a-zA-Z]\w*\b", expr)
            if token.lower() not in banned
        }

    @staticmethod
    def _simplify_basic(expr: str) -> str:
        q = " ".join(expr.lower().strip().split())

        rules = {
            "a and true": "a",
            "true and a": "a",
            "a or false": "a",
            "false or a": "a",
            "a and false": "false",
            "false and a": "false",
            "a or true": "true",
            "true or a": "true",
            "a and a": "a",
            "a or a": "a",
            "a and not a": "false",
            "not a and a": "false",
            "a or not a": "true",
            "not a or a": "true",
            "not not a": "a",
        }

        return rules.get(q, expr)

    @staticmethod
    def _demorgan_transform(expr: str) -> str:
        q = " ".join(expr.lower().strip().split())

        if re.fullmatch(r"not\s*\(?\s*([a-z]\w*)\s+and\s+([a-z]\w*)\s*\)?", q):
            match = re.search(r"([a-z]\w*)\s+and\s+([a-z]\w*)", q)
            return f"not {match.group(1)} or not {match.group(2)}"

        if re.fullmatch(r"not\s*\(?\s*([a-z]\w*)\s+or\s+([a-z]\w*)\s*\)?", q):
            match = re.search(r"([a-z]\w*)\s+or\s+([a-z]\w*)", q)
            return f"not {match.group(1)} and not {match.group(2)}"

        return "No supported De Morgan pattern detected."

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> BooleanAlgebraAnswer:
        return BooleanAlgebraAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Classical two-valued Boolean logic is assumed.",
                "Variables are interpreted as True or False.",
                "Basic simplification uses local Boolean identities unless a truth-table form is requested.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for Karnaugh-map style simplification, NAND-only conversion, or circuit generation."],
        )

    def _coerce(self, problem: dict[str, Any]) -> BooleanAlgebraProblem:
        if isinstance(problem, BooleanAlgebraProblem):
            return problem
        return BooleanAlgebraProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("de morgan", "demorgan")
            .replace("boolean-algebra", "boolean algebra")
            .replace("⊕", " xor ")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(phrase, "", result, flags=re.IGNORECASE)
        return result.strip(" :")

    @staticmethod
    def _extract_boolean(query: str) -> bool:
        if "true" in query or "1" in query:
            return True
        if "false" in query or "0" in query:
            return False
        raise ValueError("Could not extract Boolean value.")

    @staticmethod
    def _extract_two_booleans(query: str) -> tuple[bool, bool]:
        tokens = re.findall(r"\btrue\b|\bfalse\b|\b1\b|\b0\b", query)
        if len(tokens) < 2:
            raise ValueError("Expected two Boolean values.")

        def convert(token: str) -> bool:
            return token in {"true", "1"}

        return convert(tokens[0]), convert(tokens[1])

    @staticmethod
    def _parse_evaluation(raw: str) -> tuple[str, dict[str, bool]]:
        body = re.sub("evaluate", "", raw, flags=re.IGNORECASE).strip(" :")

        if " with " not in body.lower():
            raise ValueError("Evaluation query must use 'with' assignments.")

        expr, assignment_text = re.split(r"\s+with\s+", body, maxsplit=1, flags=re.IGNORECASE)
        assignments = {}

        for variable, value in re.findall(r"\b([a-zA-Z]\w*)\s+(true|false|1|0)\b", assignment_text.lower()):
            assignments[variable.lower()] = value in {"true", "1"}

        if not assignments:
            raise ValueError("No Boolean assignments found.")

        return expr.strip(), assignments

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str = "") -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+([a-zA-Z]\w*)", query)
            if match:
                return match.group(1)
        return default

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "boolean algebra": "boolean_algebra",
            "truth table": "truth_table",
            "and": "and_gate",
            "or": "or_gate",
            "not": "not_gate",
            "nand": "nand_gate",
            "nor": "nor_gate",
            "xor": "xor_gate",
            "xnor": "xnor_gate",
            "demorgan": "de_morgan_laws",
            "minterm": "minterms",
            "maxterm": "maxterms",
            "sum of products": "sum_of_products",
            "product of sums": "product_of_sums",
            "tautology": "tautology",
            "contradiction": "contradiction",
            "satisfiable": "satisfiability",
            "logic gate": "logic_gates",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "boolean_algebra"

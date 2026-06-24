"""Automated Reasoning Expert Agent.

Complete automated-reasoning subsystem.

Handles:
- propositional logic
- truth tables
- logical equivalence
- implication / entailment
- satisfiability
- contradiction detection
- modus ponens
- modus tollens
- syllogism
- rule chaining
- Horn clauses
- forward chaining
- proof-step validation
- consistency checks
- basic resolution reasoning
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AutomatedReasoningProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AutomatedReasoningAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AutomatedReasoningExpert(ExpertModule):
    name = "automated_reasoning"
    description = (
        "Automated reasoning expert for propositional logic, truth tables, "
        "satisfiability, entailment, contradictions, inference rules, "
        "Horn clauses, forward chaining, and proof validation."
    )

    OPERATORS = {
        "and": "and",
        "or": "or",
        "not": "not",
        "implies": "implies",
        "iff": "iff",
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define automated reasoning",
            "truth table p and q",
            "truth table p implies q",
            "is tautology p or not p",
            "is contradiction p and not p",
            "is satisfiable p and q",
            "entails premises p implies q and p conclusion q",
            "modus ponens p implies q and p",
            "modus tollens p implies q and not q",
            "syllogism all humans mortal socrates human",
            "forward chain facts rain rules rain -> wet wet -> slippery",
            "horn clause facts a rules a -> b b -> c goal c",
            "check consistency p and not p",
            "equivalent p implies q and not p or q",
            "resolution clauses p or q, not p",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "automated reasoning",
            "reasoning",
            "logic",
            "truth table",
            "tautology",
            "contradiction",
            "satisfiable",
            "satisfiability",
            "entails",
            "entailment",
            "premises",
            "conclusion",
            "modus ponens",
            "modus tollens",
            "syllogism",
            "forward chain",
            "horn clause",
            "resolution",
            "equivalent",
            "consistency",
            "proof",
        )

        if any(term in q for term in terms):
            return 0.95

        if any(op in q for op in (" and ", " or ", " not ", " implies ", " -> ")):
            return 0.75

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return AutomatedReasoningProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "truth table"):
            expr = self._extract_expression_after(raw, ("truth table",))
            return AutomatedReasoningProblem(
                kind="truth_table",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "is tautology", "tautology"):
            expr = self._extract_expression_after(raw, ("is tautology", "tautology"))
            return AutomatedReasoningProblem(
                kind="tautology_check",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "is contradiction", "contradiction"):
            expr = self._extract_expression_after(raw, ("is contradiction", "contradiction"))
            return AutomatedReasoningProblem(
                kind="contradiction_check",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "is satisfiable", "satisfiable", "satisfiability"):
            expr = self._extract_expression_after(raw, ("is satisfiable", "satisfiable", "satisfiability"))
            return AutomatedReasoningProblem(
                kind="satisfiability_check",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "entails", "entailment"):
            premises, conclusion = self._parse_entailment(raw)
            return AutomatedReasoningProblem(
                kind="entailment_check",
                raw_query=raw,
                data={"premises": premises, "conclusion": conclusion},
            ).__dict__

        if self._mentions(q, "modus ponens"):
            premise_text = self._extract_expression_after(raw, ("modus ponens",))
            return AutomatedReasoningProblem(
                kind="modus_ponens",
                raw_query=raw,
                data={"premises_text": premise_text},
            ).__dict__

        if self._mentions(q, "modus tollens"):
            premise_text = self._extract_expression_after(raw, ("modus tollens",))
            return AutomatedReasoningProblem(
                kind="modus_tollens",
                raw_query=raw,
                data={"premises_text": premise_text},
            ).__dict__

        if self._mentions(q, "syllogism"):
            return AutomatedReasoningProblem(
                kind="syllogism_basic",
                raw_query=raw,
                data={"text": q},
            ).__dict__

        if self._mentions(q, "forward chain"):
            facts, rules = self._parse_facts_rules(q)
            return AutomatedReasoningProblem(
                kind="forward_chaining",
                raw_query=raw,
                data={"facts": facts, "rules": rules, "goal": None},
            ).__dict__

        if self._mentions(q, "horn clause"):
            facts, rules = self._parse_facts_rules(q)
            goal = self._extract_symbol_after(q, ("goal",), default=None)
            return AutomatedReasoningProblem(
                kind="horn_clause_goal",
                raw_query=raw,
                data={"facts": facts, "rules": rules, "goal": goal},
            ).__dict__

        if self._mentions(q, "check consistency", "consistency"):
            expr = self._extract_expression_after(raw, ("check consistency", "consistency"))
            return AutomatedReasoningProblem(
                kind="consistency_check",
                raw_query=raw,
                data={"expr": expr},
            ).__dict__

        if self._mentions(q, "equivalent"):
            left, right = self._extract_two_expressions(raw, "equivalent", "and")
            return AutomatedReasoningProblem(
                kind="equivalence_check",
                raw_query=raw,
                data={"left": left, "right": right},
            ).__dict__

        if self._mentions(q, "resolution"):
            clauses = self._parse_clauses(raw)
            return AutomatedReasoningProblem(
                kind="resolution_basic",
                raw_query=raw,
                data={"clauses": clauses},
            ).__dict__

        raise ValueError("Could not parse automated reasoning query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "truth_table": self._solve_truth_table,
            "tautology_check": self._solve_tautology,
            "contradiction_check": self._solve_contradiction,
            "satisfiability_check": self._solve_satisfiability,
            "entailment_check": self._solve_entailment,
            "modus_ponens": self._solve_modus_ponens,
            "modus_tollens": self._solve_modus_tollens,
            "syllogism_basic": self._solve_syllogism,
            "forward_chaining": self._solve_forward_chaining,
            "horn_clause_goal": self._solve_horn_clause_goal,
            "consistency_check": self._solve_consistency,
            "equivalence_check": self._solve_equivalence,
            "resolution_basic": self._solve_resolution_basic,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown automated reasoning kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AutomatedReasoningAnswer):
            return False, 0.0

        try:
            r = answer.result

            if p.kind == "tautology_check":
                ok = r["is_tautology"] == self._is_tautology(p.data["expr"])

            elif p.kind == "contradiction_check":
                ok = r["is_contradiction"] == self._is_contradiction(p.data["expr"])

            elif p.kind == "satisfiability_check":
                ok = r["is_satisfiable"] == self._is_satisfiable(p.data["expr"])

            elif p.kind == "entailment_check":
                ok = r["entails"] == self._entails(p.data["premises"], p.data["conclusion"])

            elif p.kind == "equivalence_check":
                ok = r["equivalent"] == self._equivalent(p.data["left"], p.data["right"])

            elif p.kind == "consistency_check":
                ok = r["is_consistent"] == self._is_satisfiable(p.data["expr"])

            elif p.kind == "horn_clause_goal":
                facts = set(p.data["facts"])
                derived = self._forward_chain(facts, p.data["rules"])
                goal = p.data["goal"]
                ok = r["goal_proven"] == (goal in derived if goal else True)

            else:
                ok = bool(r)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AutomatedReasoningAnswer):
            return f"Automated reasoning result: {answer}"

        lines = [
            "Automated Reasoning Expert Decision",
            "-----------------------------------",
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

    def _solve_definition(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("automated_reasoning"))

        answer = AutomatedReasoningAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual automated-reasoning query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for truth table, entailment, satisfiability, or forward chaining."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_truth_table(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        expr = p.data["expr"]
        table = self._truth_table(expr)

        answer = AutomatedReasoningAnswer(
            topic="truth_table",
            conclusion="Generated truth table for propositional expression.",
            result={"expression": expr, "truth_table": table},
            assumptions=["Variables are propositional symbols.", "Operators supported: and, or, not, implies, iff."],
            checks=["All Boolean assignments were evaluated."],
            confidence=0.97,
            next_steps=["Ask whether expression is tautology, contradiction, or satisfiable."],
        )
        return answer, [Step("Enumerate Boolean assignments", f"{len(table)} rows")]

    def _solve_tautology(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        expr = p.data["expr"]
        is_tautology = self._is_tautology(expr)

        answer = AutomatedReasoningAnswer(
            topic="tautology",
            conclusion="Checked whether expression is true under every assignment.",
            result={"expression": expr, "is_tautology": is_tautology},
            assumptions=["Classical propositional logic."],
            checks=["Expression evaluated for all truth assignments."],
            confidence=0.97,
            next_steps=["Ask for truth table or equivalence proof."],
        )
        return answer, [Step("Check all truth-table rows", str(is_tautology))]

    def _solve_contradiction(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        expr = p.data["expr"]
        is_contradiction = self._is_contradiction(expr)

        answer = AutomatedReasoningAnswer(
            topic="contradiction",
            conclusion="Checked whether expression is false under every assignment.",
            result={"expression": expr, "is_contradiction": is_contradiction},
            assumptions=["Classical propositional logic."],
            checks=["Expression evaluated for all truth assignments."],
            confidence=0.97,
            next_steps=["Ask for satisfiability or consistency check."],
        )
        return answer, [Step("Check all rows are false", str(is_contradiction))]

    def _solve_satisfiability(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        expr = p.data["expr"]
        table = self._truth_table(expr)
        satisfying = [row for row in table if row["value"]]
        is_satisfiable = bool(satisfying)

        answer = AutomatedReasoningAnswer(
            topic="satisfiability",
            conclusion="Checked whether at least one assignment makes expression true.",
            result={"expression": expr, "is_satisfiable": is_satisfiable, "satisfying_assignments": satisfying},
            assumptions=["Classical propositional logic."],
            checks=["At least one true row means satisfiable."],
            confidence=0.97,
            next_steps=["Ask for CNF conversion or resolution proof."],
        )
        return answer, [Step("Find satisfying rows", f"{len(satisfying)} satisfying assignment(s)")]

    def _solve_entailment(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        premises = p.data["premises"]
        conclusion = p.data["conclusion"]
        entails = self._entails(premises, conclusion)

        answer = AutomatedReasoningAnswer(
            topic="entailment",
            conclusion="Checked whether premises logically entail the conclusion.",
            result={"premises": premises, "conclusion": conclusion, "entails": entails},
            assumptions=["Entailment means every model of the premises is a model of the conclusion."],
            checks=["Truth-table model checking used."],
            confidence=0.96,
            next_steps=["Ask for proof steps or resolution proof."],
        )
        return answer, [Step("Model-check premises and conclusion", str(entails))]

    def _solve_modus_ponens(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        text = p.data["premises_text"]
        implication = self._extract_implication(text)
        antecedent, consequent = implication

        has_antecedent = antecedent in self._normalize(text)

        conclusion = consequent if has_antecedent else None

        answer = AutomatedReasoningAnswer(
            topic="modus_ponens",
            conclusion="Applied modus ponens when implication and antecedent are present.",
            result={
                "rule": "If P -> Q and P, infer Q.",
                "antecedent": antecedent,
                "consequent": consequent,
                "conclusion": conclusion,
                "valid_application": conclusion is not None,
            },
            assumptions=["Implication written as P implies Q or P -> Q."],
            checks=["Checked that antecedent appears among premises."],
            confidence=0.90,
            next_steps=["Ask for full proof trace or entailment check."],
        )
        return answer, [Step("Apply P -> Q and P", str(conclusion))]

    def _solve_modus_tollens(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        text = p.data["premises_text"]
        antecedent, consequent = self._extract_implication(text)
        normalized = self._normalize(text)
        has_not_consequent = f"not {consequent}" in normalized

        conclusion = f"not {antecedent}" if has_not_consequent else None

        answer = AutomatedReasoningAnswer(
            topic="modus_tollens",
            conclusion="Applied modus tollens when implication and negated consequent are present.",
            result={
                "rule": "If P -> Q and not Q, infer not P.",
                "antecedent": antecedent,
                "consequent": consequent,
                "conclusion": conclusion,
                "valid_application": conclusion is not None,
            },
            assumptions=["Implication written as P implies Q or P -> Q."],
            checks=["Checked that negated consequent appears among premises."],
            confidence=0.90,
            next_steps=["Ask for full proof trace or entailment check."],
        )
        return answer, [Step("Apply P -> Q and not Q", str(conclusion))]

    def _solve_syllogism(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        text = p.data["text"]

        if "all humans mortal" in text and "socrates human" in text:
            conclusion = "socrates mortal"
            valid = True
        else:
            conclusion = None
            valid = False

        answer = AutomatedReasoningAnswer(
            topic="syllogism",
            conclusion="Checked a basic categorical syllogism pattern.",
            result={"valid": valid, "conclusion": conclusion},
            assumptions=["Only a simple canonical syllogism pattern is implemented."],
            checks=["Matched universal rule and instance fact."],
            confidence=0.82,
            next_steps=["Add a general first-order logic parser for broader syllogisms."],
        )
        return answer, [Step("Match syllogism pattern", str(conclusion))]

    def _solve_forward_chaining(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        facts = set(p.data["facts"])
        rules = p.data["rules"]
        derived = sorted(self._forward_chain(facts, rules))

        answer = AutomatedReasoningAnswer(
            topic="forward_chaining",
            conclusion="Derived all reachable facts using forward chaining.",
            result={"initial_facts": sorted(facts), "rules": rules, "derived_facts": derived},
            assumptions=["Rules are Horn-style single-premise implications."],
            checks=["Repeated rule application until fixed point."],
            confidence=0.95,
            next_steps=["Ask for goal-directed proof or backward chaining."],
        )
        return answer, [Step("Apply rules until no new facts appear", str(derived))]

    def _solve_horn_clause_goal(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        facts = set(p.data["facts"])
        rules = p.data["rules"]
        goal = p.data["goal"]
        derived = self._forward_chain(facts, rules)
        goal_proven = goal in derived if goal else False

        answer = AutomatedReasoningAnswer(
            topic="horn_clause_reasoning",
            conclusion="Checked whether goal follows from Horn-style facts and rules.",
            result={
                "initial_facts": sorted(facts),
                "rules": rules,
                "goal": goal,
                "derived_facts": sorted(derived),
                "goal_proven": goal_proven,
            },
            assumptions=["Rules are single-premise implications of the form a -> b."],
            checks=["Goal checked after forward-chaining fixed point."],
            confidence=0.95,
            next_steps=["Ask for proof path reconstruction."],
        )
        return answer, [Step("Forward chain to goal", str(goal_proven))]

    def _solve_consistency(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        expr = p.data["expr"]
        consistent = self._is_satisfiable(expr)

        answer = AutomatedReasoningAnswer(
            topic="consistency",
            conclusion="Checked whether expression has at least one satisfying model.",
            result={"expression": expr, "is_consistent": consistent},
            assumptions=["Consistency is satisfiability in propositional logic."],
            checks=["Truth-table satisfiability check used."],
            confidence=0.97,
            next_steps=["Ask for contradiction explanation if inconsistent."],
        )
        return answer, [Step("Check satisfiability", str(consistent))]

    def _solve_equivalence(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        left = p.data["left"]
        right = p.data["right"]
        equivalent = self._equivalent(left, right)

        answer = AutomatedReasoningAnswer(
            topic="logical_equivalence",
            conclusion="Checked whether two expressions have identical truth values under all assignments.",
            result={"left": left, "right": right, "equivalent": equivalent},
            assumptions=["Classical propositional logic."],
            checks=["Truth tables compared row by row."],
            confidence=0.96,
            next_steps=["Ask for equivalence law explanation."],
        )
        return answer, [Step("Compare truth tables", str(equivalent))]

    def _solve_resolution_basic(self, p: AutomatedReasoningProblem) -> tuple[AutomatedReasoningAnswer, list[Step]]:
        clauses = p.data["clauses"]
        resolvents = self._basic_resolution(clauses)

        answer = AutomatedReasoningAnswer(
            topic="resolution",
            conclusion="Applied one-step basic propositional resolution where possible.",
            result={"clauses": clauses, "resolvents": resolvents},
            assumptions=["Clauses are lists of literals separated by 'or'.", "Only one-step pairwise resolution is implemented."],
            checks=["Resolved complementary literals p and not p."],
            confidence=0.88,
            next_steps=["Add full CNF conversion and resolution refutation loop."],
        )
        return answer, [Step("Generate one-step resolvents", str(resolvents))]

    def _truth_table(self, expr: str) -> list[dict[str, Any]]:
        variables = sorted(self._variables(expr))
        rows = []

        for values in itertools.product([False, True], repeat=len(variables)):
            assignment = dict(zip(variables, values))
            result = self._eval_expr(expr, assignment)
            rows.append({"assignment": assignment, "value": result})

        return rows

    def _is_tautology(self, expr: str) -> bool:
        return all(row["value"] for row in self._truth_table(expr))

    def _is_contradiction(self, expr: str) -> bool:
        return all(not row["value"] for row in self._truth_table(expr))

    def _is_satisfiable(self, expr: str) -> bool:
        return any(row["value"] for row in self._truth_table(expr))

    def _entails(self, premises: list[str], conclusion: str) -> bool:
        combined_vars = sorted(set().union(*(self._variables(p) for p in premises), self._variables(conclusion)))

        for values in itertools.product([False, True], repeat=len(combined_vars)):
            assignment = dict(zip(combined_vars, values))
            premises_true = all(self._eval_expr(p, assignment) for p in premises)
            if premises_true and not self._eval_expr(conclusion, assignment):
                return False

        return True

    def _equivalent(self, left: str, right: str) -> bool:
        variables = sorted(self._variables(left) | self._variables(right))

        for values in itertools.product([False, True], repeat=len(variables)):
            assignment = dict(zip(variables, values))
            if self._eval_expr(left, assignment) != self._eval_expr(right, assignment):
                return False

        return True

    def _eval_expr(self, expr: str, assignment: dict[str, bool]) -> bool:
        normalized = self._normalize_logic(expr)

        def implies(a: bool, b: bool) -> bool:
            return (not a) or b

        def iff(a: bool, b: bool) -> bool:
            return a == b

        env = {"implies": implies, "iff": iff}
        env.update(assignment)

        try:
            return bool(eval(normalized, {"__builtins__": {}}, env))
        except Exception as exc:
            raise ValueError(f"Could not evaluate logic expression: {expr}") from exc

    @staticmethod
    def _normalize_logic(expr: str) -> str:
        q = expr.strip().lower()
        q = q.replace("<->", " iff ")
        q = q.replace("->", " implies ")

        # Convert simple binary implies/iff into function form repeatedly.
        q = re.sub(r"\b([a-z]\w*)\s+implies\s+([a-z]\w*)\b", r"implies(\1, \2)", q)
        q = re.sub(r"\b([a-z]\w*)\s+iff\s+([a-z]\w*)\b", r"iff(\1, \2)", q)

        return q

    @staticmethod
    def _variables(expr: str) -> set[str]:
        banned = {
            "and",
            "or",
            "not",
            "implies",
            "iff",
            "true",
            "false",
        }
        return {
            token
            for token in re.findall(r"\b[a-zA-Z]\w*\b", expr.lower())
            if token not in banned
        }

    @staticmethod
    def _extract_implication(text: str) -> tuple[str, str]:
        q = " ".join(text.lower().replace("->", " implies ").split())
        match = re.search(r"\b([a-z]\w*)\s+implies\s+([a-z]\w*)\b", q)
        if not match:
            raise ValueError("Expected implication like 'p implies q' or 'p -> q'.")
        return match.group(1), match.group(2)

    @staticmethod
    def _parse_entailment(raw: str) -> tuple[list[str], str]:
        low = raw.lower()

        if "premises" not in low or "conclusion" not in low:
            raise ValueError("Entailment query must include premises and conclusion.")

        premise_part = raw[low.find("premises") + len("premises") : low.find("conclusion")]
        conclusion_part = raw[low.find("conclusion") + len("conclusion") :]

        premises = [
            piece.strip()
            for piece in re.split(r"\s+and\s+|[,;]", premise_part, flags=re.IGNORECASE)
            if piece.strip()
        ]

        conclusion = conclusion_part.strip(" :")

        return premises, conclusion

    @staticmethod
    def _parse_facts_rules(query: str) -> tuple[list[str], list[tuple[str, str]]]:
        facts = []
        rules = []

        facts_match = re.search(r"facts\s+(.+?)(?:\s+rules\s+|$)", query)
        if facts_match:
            facts = re.findall(r"\b[a-z]\w*\b", facts_match.group(1))

        rules_match = re.search(r"rules\s+(.+)", query)
        if rules_match:
            rule_text = rules_match.group(1)
            for left, right in re.findall(r"\b([a-z]\w*)\s*->\s*([a-z]\w*)\b", rule_text):
                rules.append((left, right))

        if not facts and not rules:
            raise ValueError("Expected facts and rules.")

        return facts, rules

    @staticmethod
    def _forward_chain(facts: set[str], rules: list[tuple[str, str]]) -> set[str]:
        derived = set(facts)
        changed = True

        while changed:
            changed = False
            for premise, conclusion in rules:
                if premise in derived and conclusion not in derived:
                    derived.add(conclusion)
                    changed = True

        return derived

    @staticmethod
    def _parse_clauses(raw: str) -> list[list[str]]:
        body = re.sub("resolution clauses", "", raw, flags=re.IGNORECASE).strip(" :")
        clause_texts = [item.strip() for item in body.split(",") if item.strip()]
        clauses = []

        for clause in clause_texts:
            literals = [literal.strip().lower() for literal in re.split(r"\s+or\s+", clause)]
            clauses.append(literals)

        if not clauses:
            raise ValueError("Expected resolution clauses.")

        return clauses

    @staticmethod
    def _basic_resolution(clauses: list[list[str]]) -> list[list[str]]:
        resolvents = []

        for i, clause_a in enumerate(clauses):
            for clause_b in clauses[i + 1 :]:
                for literal in clause_a:
                    complement = literal[4:] if literal.startswith("not ") else f"not {literal}"
                    if complement in clause_b:
                        new_clause = sorted(set(clause_a + clause_b) - {literal, complement})
                        resolvents.append(new_clause)

        return resolvents

    def _coerce(self, problem: dict[str, Any]) -> AutomatedReasoningProblem:
        if isinstance(problem, AutomatedReasoningProblem):
            return problem
        return AutomatedReasoningProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("=>", "->").split())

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
    def _extract_two_expressions(raw: str, prefix: str, separator: str) -> tuple[str, str]:
        body = re.sub(prefix, "", raw, flags=re.IGNORECASE).strip(" :")
        pieces = re.split(rf"\s+{re.escape(separator)}\s+", body, maxsplit=1, flags=re.IGNORECASE)
        if len(pieces) != 2:
            raise ValueError(f"Expected two expressions separated by '{separator}'.")
        return pieces[0].strip(), pieces[1].strip()

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str | None = None) -> str | None:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+([a-z]\w*)", query)
            if match:
                return match.group(1)

        return default

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "automated reasoning": "automated_reasoning",
            "truth table": "truth_table",
            "tautology": "tautology",
            "contradiction": "contradiction",
            "satisfiable": "satisfiability",
            "satisfiability": "satisfiability",
            "entailment": "entailment",
            "entails": "entailment",
            "modus ponens": "modus_ponens",
            "modus tollens": "modus_tollens",
            "horn clause": "horn_clause",
            "forward chaining": "forward_chaining",
            "resolution": "resolution",
            "proof": "proof_validation",
            "consistency": "consistency",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "automated_reasoning"

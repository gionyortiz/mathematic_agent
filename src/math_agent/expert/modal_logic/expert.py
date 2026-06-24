"""Modal Logic Expert Agent.

Deployment-ready modal-logic reasoning subsystem.

Supported capabilities include:
- modal-logic, Kripke-frame, and Kripke-model definitions
- finite-frame property checks (reflexive, serial, symmetric, transitive,
  Euclidean, antisymmetric, preorder, equivalence)
- normal modal systems K, D, T, B, K4, K5, KD45, S4, and S5
- axiom/frame correspondence checks for K, D, T, B, 4, and 5
- modal duality checks
- modal formula parsing and evaluation over finite Kripke models
- truth sets, model validity, model satisfiability, and counterexamples
- formula equivalence inside a supplied model
- modal depth and propositional-atom extraction
- accessibility successors, generated submodels, and relation closures
- finite pointed-model bisimulation checks
- necessitation-rule applicability checks
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


Formula = tuple[Any, ...]
Relation = list[list[bool]]
Valuation = dict[str, set[int]]


@dataclass(frozen=True)
class ModalLogicProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ModalLogicAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class _FormulaParser:
    """Small recursive-descent parser for propositional modal formulas."""

    _TOKEN_RE = re.compile(
        r"\s*(<->|↔|->|→|\[\]|<>|□|◇|¬|~|!|\(|\)|&|∧|\||∨|[A-Za-z_][A-Za-z0-9_]*)"
    )

    def __init__(self, text: str):
        self.original = text
        self.tokens = self._tokenize(text)
        self.position = 0

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        tokens: list[str] = []
        position = 0
        while position < len(text):
            match = cls._TOKEN_RE.match(text, position)
            if not match:
                if text[position:].strip() == "":
                    break
                raise ValueError(f"Invalid modal-formula token near: {text[position:position + 20]!r}")
            token = match.group(1)
            tokens.append(token)
            position = match.end()
        if not tokens:
            raise ValueError("Modal formula cannot be empty.")
        return tokens

    def parse(self) -> Formula:
        formula = self._parse_iff()
        if self.position != len(self.tokens):
            raise ValueError(f"Unexpected token in modal formula: {self.tokens[self.position]!r}")
        return formula

    def _peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def _consume(self) -> str:
        token = self._peek()
        if token is None:
            raise ValueError("Unexpected end of modal formula.")
        self.position += 1
        return token

    @staticmethod
    def _word(token: str | None) -> str:
        return token.lower() if token is not None else ""

    def _parse_iff(self) -> Formula:
        left = self._parse_implies()
        while self._word(self._peek()) in {"iff", "<->", "↔"}:
            self._consume()
            right = self._parse_implies()
            left = ("iff", left, right)
        return left

    def _parse_implies(self) -> Formula:
        left = self._parse_or()
        if self._word(self._peek()) in {"implies", "->", "→"}:
            self._consume()
            right = self._parse_implies()
            return ("implies", left, right)
        return left

    def _parse_or(self) -> Formula:
        left = self._parse_and()
        while self._word(self._peek()) in {"or", "|", "∨"}:
            self._consume()
            right = self._parse_and()
            left = ("or", left, right)
        return left

    def _parse_and(self) -> Formula:
        left = self._parse_unary()
        while self._word(self._peek()) in {"and", "&", "∧"}:
            self._consume()
            right = self._parse_unary()
            left = ("and", left, right)
        return left

    def _parse_unary(self) -> Formula:
        token = self._peek()
        word = self._word(token)

        if word in {"not", "!", "~", "¬"}:
            self._consume()
            return ("not", self._parse_unary())

        if word in {"box", "[]", "□", "necessarily"}:
            self._consume()
            return ("box", self._parse_unary())

        if word in {"diamond", "<>", "◇", "possibly"}:
            self._consume()
            return ("diamond", self._parse_unary())

        if token == "(":
            self._consume()
            inside = self._parse_iff()
            if self._consume() != ")":
                raise ValueError("Expected closing parenthesis in modal formula.")
            return inside

        if word in {"true", "top", "⊤"}:
            self._consume()
            return ("const", True)

        if word in {"false", "bottom", "⊥"}:
            self._consume()
            return ("const", False)

        if token is None:
            raise ValueError("Unexpected end of modal formula.")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token):
            raise ValueError(f"Expected atom or unary modal operator, got {token!r}.")

        self._consume()
        return ("atom", token.lower())


class ModalLogicExpert(ExpertModule):
    """Finite-model modal-logic expert compatible with ``ExpertModule``."""

    name = "modal_logic"
    description = (
        "Modal logic expert for Kripke semantics, finite-frame properties, normal modal systems, "
        "axiom correspondences, formula evaluation, validity, satisfiability, duality, and bisimulation."
    )

    EPSILON = 1e-12

    _SYSTEM_AXIOMS: dict[str, set[str]] = {
        "k": {"k"},
        "d": {"k", "d"},
        "t": {"k", "d", "t"},
        "b": {"k", "b"},
        "k4": {"k", "4"},
        "k5": {"k", "5"},
        "kd45": {"k", "d", "4", "5"},
        "s4": {"k", "d", "t", "4"},
        "s5": {"k", "d", "t", "b", "4", "5"},
    }

    _SYSTEM_REQUIRED_PROPERTIES: dict[str, set[str]] = {
        "k": set(),
        "d": {"serial"},
        "t": {"reflexive"},
        "b": {"symmetric"},
        "k4": {"transitive"},
        "k5": {"euclidean"},
        "kd45": {"serial", "transitive", "euclidean"},
        "s4": {"reflexive", "transitive"},
        "s5": {"reflexive", "euclidean"},
    }

    _AXIOM_PROPERTY: dict[str, str | None] = {
        "k": None,
        "d": "serial",
        "t": "reflexive",
        "b": "symmetric",
        "4": "transitive",
        "5": "euclidean",
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define modal logic",
            "define kripke model",
            "frame properties relation 1 1;0 1",
            "frame property property transitive relation 1 1;0 1",
            "axiom correspondence axiom t relation 1 1;0 1",
            "system axioms system s4",
            "system inclusion from s5 to s4",
            "duality check lhs diamond (p and q) rhs not box not (p and q)",
            "modal depth formula box (p and diamond q)",
            "formula atoms formula box (p implies diamond q)",
            "model evaluate formula box p world 0 relation 0 1;0 1 valuation p:0,1",
            "truth set formula diamond p relation 0 1;0 0 valuation p:0,1",
            "model valid formula p or not p relation 1 valuation p:0",
            "model satisfiable formula p relation 1 valuation p:1",
            "model counterexample formula box p relation 0 1;0 0 valuation p:0,0",
            "model equivalence lhs diamond p rhs not box not p relation 0 1;0 0 valuation p:0,1",
            "successors world 0 relation 0 1;0 0",
            "generated submodel start 0 relation 0 1 0;0 0 1;0 0 0",
            "reflexive closure relation 0 1;0 0",
            "transitive closure relation 0 1 0;0 0 1;0 0 0",
            "frame system check system s4 relation 1 1;0 1",
            "necessitation check theorem true",
            "bisimulation check relation1 0 1;0 0 valuation1 p:0,1 world1 0 relation2 0 1;0 0 valuation2 p:0,1 world2 0",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        strong_terms = (
            "modal logic",
            "kripke",
            "frame properties",
            "frame property",
            "axiom correspondence",
            "system axioms",
            "system inclusion",
            "modal depth",
            "formula atoms",
            "model evaluate",
            "truth set",
            "model valid",
            "model satisfiable",
            "model counterexample",
            "model equivalence",
            "bisimulation",
            "necessitation",
            "reflexive closure",
            "transitive closure",
            "generated submodel",
        )
        weak_terms = ("box", "diamond", "necessarily", "possibly", "axiom t", "axiom 4", "axiom 5")
        if any(term in q for term in strong_terms):
            return 0.97
        if any(term in q for term in weak_terms):
            return 0.78
        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "definition", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "kripke model"):
            return self._mk("kripke_model_structure", raw, {})

        if self._mentions(q, "kripke frame"):
            return self._mk("kripke_frame_structure", raw, {})

        if self._mentions(q, "frame properties", "classify frame"):
            relation = self._extract_relation_after(raw, "relation")
            return self._mk("frame_properties", raw, {"relation": relation})

        if self._mentions(q, "frame property"):
            property_name = self._extract_word_after(raw, ("property",), default="")
            relation = self._extract_relation_after(raw, "relation")
            return self._mk(
                "frame_property_check",
                raw,
                {"property": self._normalize_property(property_name), "relation": relation},
            )

        direct_property = self._detect_direct_property_query(q)
        if direct_property is not None:
            relation = self._extract_relation_after(raw, "relation")
            return self._mk(
                "frame_property_check",
                raw,
                {"property": direct_property, "relation": relation},
            )

        if self._mentions(q, "axiom correspondence", "axiom frame check"):
            axiom = self._normalize_axiom(self._extract_last_word_after(raw, ("axiom",), default=""))
            relation = self._extract_relation_after(raw, "relation")
            return self._mk("axiom_correspondence", raw, {"axiom": axiom, "relation": relation})

        if self._mentions(q, "axiom k check", "axiom d check", "axiom t check", "axiom b check", "axiom 4 check", "axiom 5 check"):
            axiom_match = re.search(r"\baxiom\s+(k|d|t|b|4|5)\b", q)
            if not axiom_match:
                raise ValueError("Could not identify modal axiom.")
            axiom = self._normalize_axiom(axiom_match.group(1))
            property_name = self._AXIOM_PROPERTY[axiom]
            property_value = None if property_name is None else self._extract_optional_bool_after(
                q, (property_name,), default=None
            )
            return self._mk(
                "axiom_schema_check",
                raw,
                {"axiom": axiom, "property": property_name, "property_value": property_value},
            )

        if self._mentions(q, "system axioms"):
            system = self._normalize_system(self._extract_last_word_after(raw, ("system",), default=""))
            return self._mk("system_axioms", raw, {"system": system})

        if self._mentions(q, "system inclusion", "system contains"):
            source = self._normalize_system(self._extract_word_after(raw, ("from", "source"), default=""))
            target = self._normalize_system(self._extract_word_after(raw, ("to", "target"), default=""))
            return self._mk("system_inclusion", raw, {"source": source, "target": target})

        if self._mentions(q, "frame system check", "frame validates system"):
            system = self._normalize_system(self._extract_last_word_after(raw, ("system",), default=""))
            relation = self._extract_relation_after(raw, "relation")
            return self._mk("frame_system_check", raw, {"system": system, "relation": relation})

        if self._mentions(q, "duality check", "modal duality"):
            lhs = self._extract_formula_between(raw, ("lhs", "left", "expression"), ("rhs", "right", "equivalent"))
            rhs = self._extract_formula_after(raw, ("rhs", "right", "equivalent"))
            if not lhs or not rhs:
                pair = self._extract_duality_pair(raw)
                lhs = lhs or pair["lhs"]
                rhs = rhs or pair["rhs"]
            if not lhs or not rhs:
                raise ValueError("Duality check requires both lhs and rhs formulas.")
            return self._mk("duality_check", raw, {"lhs": lhs, "rhs": rhs})

        if self._mentions(q, "modal depth"):
            formula = self._extract_formula_after(raw, ("formula",))
            return self._mk("modal_depth", raw, {"formula": formula})

        if self._mentions(q, "formula atoms", "propositional atoms"):
            formula = self._extract_formula_after(raw, ("formula",))
            return self._mk("formula_atoms", raw, {"formula": formula})

        if self._mentions(q, "model evaluate", "evaluate formula"):
            formula = self._extract_formula_between(raw, ("formula",), ("world",))
            world = int(self._extract_number_after(q, ("world",)))
            relation_text = self._extract_text_between(raw, "relation", ("valuation",))
            relation = self._parse_relation_matrix(relation_text)
            valuation_text = self._extract_text_after_label(raw, "valuation")
            valuation = self._parse_valuation(valuation_text, len(relation))
            return self._mk(
                "model_evaluate",
                raw,
                {"formula": formula, "world": world, "relation": relation, "valuation": valuation},
            )

        if self._mentions(q, "truth set"):
            formula = self._extract_formula_between(raw, ("formula",), ("relation",))
            relation_text = self._extract_text_between(raw, "relation", ("valuation",))
            relation = self._parse_relation_matrix(relation_text)
            valuation = self._parse_valuation(self._extract_text_after_label(raw, "valuation"), len(relation))
            return self._mk(
                "truth_set",
                raw,
                {"formula": formula, "relation": relation, "valuation": valuation},
            )

        if self._mentions(q, "model valid", "valid in model"):
            formula = self._extract_formula_between(raw, ("formula",), ("relation",))
            relation_text = self._extract_text_between(raw, "relation", ("valuation",))
            relation = self._parse_relation_matrix(relation_text)
            valuation = self._parse_valuation(self._extract_text_after_label(raw, "valuation"), len(relation))
            return self._mk(
                "model_valid",
                raw,
                {"formula": formula, "relation": relation, "valuation": valuation},
            )

        if self._mentions(q, "model satisfiable", "satisfiable in model"):
            formula = self._extract_formula_between(raw, ("formula",), ("relation",))
            relation_text = self._extract_text_between(raw, "relation", ("valuation",))
            relation = self._parse_relation_matrix(relation_text)
            valuation = self._parse_valuation(self._extract_text_after_label(raw, "valuation"), len(relation))
            return self._mk(
                "model_satisfiable",
                raw,
                {"formula": formula, "relation": relation, "valuation": valuation},
            )

        if self._mentions(q, "model counterexample", "counterexample in model"):
            formula = self._extract_formula_between(raw, ("formula",), ("relation",))
            relation_text = self._extract_text_between(raw, "relation", ("valuation",))
            relation = self._parse_relation_matrix(relation_text)
            valuation = self._parse_valuation(self._extract_text_after_label(raw, "valuation"), len(relation))
            return self._mk(
                "model_counterexample",
                raw,
                {"formula": formula, "relation": relation, "valuation": valuation},
            )

        if self._mentions(q, "model equivalence", "equivalent in model"):
            lhs = self._extract_formula_between(raw, ("lhs",), ("rhs",))
            rhs = self._extract_formula_between(raw, ("rhs",), ("relation",))
            relation_text = self._extract_text_between(raw, "relation", ("valuation",))
            relation = self._parse_relation_matrix(relation_text)
            valuation = self._parse_valuation(self._extract_text_after_label(raw, "valuation"), len(relation))
            return self._mk(
                "model_equivalence",
                raw,
                {"lhs": lhs, "rhs": rhs, "relation": relation, "valuation": valuation},
            )

        if self._mentions(q, "successors"):
            world = int(self._extract_number_after(q, ("world",)))
            relation = self._extract_relation_after(raw, "relation")
            return self._mk("successors", raw, {"world": world, "relation": relation})

        if self._mentions(q, "generated submodel", "reachable worlds"):
            start = int(self._extract_number_after(q, ("start", "world")))
            relation = self._extract_relation_after(raw, "relation")
            return self._mk("generated_submodel", raw, {"start": start, "relation": relation})

        if self._mentions(q, "reflexive closure"):
            relation = self._extract_relation_after(raw, "relation")
            return self._mk("reflexive_closure", raw, {"relation": relation})

        if self._mentions(q, "transitive closure"):
            relation = self._extract_relation_after(raw, "relation")
            return self._mk("transitive_closure", raw, {"relation": relation})

        if self._mentions(q, "bisimulation check", "bisimilar"):
            relation1_text = self._extract_text_between(raw, "relation1", ("valuation1",))
            relation1 = self._parse_relation_matrix(relation1_text)
            valuation1_text = self._extract_text_between(raw, "valuation1", ("world1",))
            valuation1 = self._parse_valuation(valuation1_text, len(relation1))
            world1 = int(self._extract_number_after(q, ("world1",)))

            relation2_text = self._extract_text_between(raw, "relation2", ("valuation2",))
            relation2 = self._parse_relation_matrix(relation2_text)
            valuation2_text = self._extract_text_between(raw, "valuation2", ("world2",))
            valuation2 = self._parse_valuation(valuation2_text, len(relation2))
            world2 = int(self._extract_number_after(q, ("world2",)))

            return self._mk(
                "bisimulation_check",
                raw,
                {
                    "relation1": relation1,
                    "valuation1": valuation1,
                    "world1": world1,
                    "relation2": relation2,
                    "valuation2": valuation2,
                    "world2": world2,
                },
            )

        if self._mentions(q, "necessitation"):
            theorem = self._extract_optional_bool_after(q, ("theorem",), default=True)
            return self._mk("necessitation_check", raw, {"theorem": theorem})

        raise ValueError("Could not parse modal logic query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "kripke_frame_structure": self._solve_kripke_frame_structure,
            "kripke_model_structure": self._solve_kripke_model_structure,
            "frame_properties": self._solve_frame_properties,
            "frame_property_check": self._solve_frame_property_check,
            "axiom_correspondence": self._solve_axiom_correspondence,
            "axiom_schema_check": self._solve_axiom_schema_check,
            "system_axioms": self._solve_system_axioms,
            "system_inclusion": self._solve_system_inclusion,
            "frame_system_check": self._solve_frame_system_check,
            "duality_check": self._solve_duality_check,
            "modal_depth": self._solve_modal_depth,
            "formula_atoms": self._solve_formula_atoms,
            "model_evaluate": self._solve_model_evaluate,
            "truth_set": self._solve_truth_set,
            "model_valid": self._solve_model_valid,
            "model_satisfiable": self._solve_model_satisfiable,
            "model_counterexample": self._solve_model_counterexample,
            "model_equivalence": self._solve_model_equivalence,
            "successors": self._solve_successors,
            "generated_submodel": self._solve_generated_submodel,
            "reflexive_closure": self._solve_reflexive_closure,
            "transitive_closure": self._solve_transitive_closure,
            "bisimulation_check": self._solve_bisimulation_check,
            "necessitation_check": self._solve_necessitation_check,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown modal logic kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, ModalLogicAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            if key not in answer.result:
                return False, 0.0
            actual = answer.result[key]
            ok = self._nested_equal(actual, value)
            return ok, answer.confidence if ok else 0.0
        except (KeyError, TypeError, ValueError, IndexError):
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ModalLogicAnswer):
            return f"Modal logic result: {answer}"

        lines = [
            "Modal Logic Expert Decision",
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

        if answer.next_steps:
            lines.extend(["", "Next recommended steps:"])
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    # ------------------------------------------------------------------
    # Solvers
    # ------------------------------------------------------------------

    def _solve_definition(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["modal_logic"])
        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.97,
        )
        return answer, [Step("Retrieve modal-logic concept definition", topic)]

    def _solve_kripke_frame_structure(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        _ = p
        answer = self._answer(
            "kripke_frame",
            "Provided the standard Kripke-frame structure.",
            {"form": "(W, R)", "components": ["worlds", "accessibility_relation"]},
            0.99,
        )
        return answer, [Step("State the relational frame", "frame=(W,R)")]

    def _solve_kripke_model_structure(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        _ = p
        answer = self._answer(
            "kripke_model",
            "Provided the standard Kripke-model structure.",
            {"form": "(W, R, V)", "components": ["worlds", "accessibility_relation", "valuation"]},
            0.99,
        )
        return answer, [Step("Extend a frame with a propositional valuation", "model=(W,R,V)")]

    def _solve_frame_properties(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        properties = self._frame_properties(p.data["relation"])
        answer = self._answer(
            "frame_properties",
            "Computed structural properties of the finite Kripke frame.",
            properties,
            0.99,
        )
        return answer, [Step("Check accessibility relation against standard frame-property definitions", str(properties))]

    def _solve_frame_property_check(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        property_name = p.data["property"]
        properties = self._frame_properties(p.data["relation"])
        if property_name not in properties:
            raise ValueError(f"Unsupported frame property: {property_name}")
        value = properties[property_name]
        answer = self._answer(
            "frame_property_check",
            f"Checked whether the frame is {property_name}.",
            {"property": property_name, "holds": value},
            0.99,
        )
        return answer, [Step(f"Apply the {property_name} accessibility condition", str(value))]

    def _solve_axiom_correspondence(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        axiom = p.data["axiom"]
        property_name = self._AXIOM_PROPERTY[axiom]
        if property_name is None:
            valid = True
        else:
            valid = self._frame_properties(p.data["relation"])[property_name]
        answer = self._answer(
            "axiom_correspondence",
            f"Checked frame correspondence for modal axiom {axiom.upper()}.",
            {"axiom": axiom, "required_property": property_name, "valid_on_frame": valid},
            0.99,
        )
        expression = "all Kripke frames" if property_name is None else property_name
        return answer, [Step("Use standard first-order frame correspondence", expression)]

    def _solve_axiom_schema_check(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        axiom = p.data["axiom"]
        property_name = p.data["property"]
        property_value = p.data["property_value"]
        if property_name is None:
            valid: bool | None = True
            known = True
        else:
            valid = property_value
            known = property_value is not None
        conclusion = (
            f"Axiom {axiom.upper()} is valid under the supplied frame-property condition."
            if known
            else f"Axiom {axiom.upper()} requires the {property_name} frame condition; no truth value was supplied."
        )
        answer = self._answer(
            "axiom_schema_check",
            conclusion,
            {
                "axiom": axiom,
                "required_property": property_name,
                "condition_known": known,
                "valid": valid,
            },
            0.99 if known else 0.94,
        )
        expression = "valid on all normal Kripke frames" if property_name is None else f"{property_name}={property_value}"
        return answer, [Step("Apply the axiom/frame correspondence", expression)]

    def _solve_system_axioms(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        system = p.data["system"]
        axioms = sorted(self._SYSTEM_AXIOMS[system], key=self._axiom_sort_key)
        required = sorted(self._SYSTEM_REQUIRED_PROPERTIES[system])
        answer = self._answer(
            "system_axioms",
            f"Returned the axiom and frame-condition profile for {system.upper()}.",
            {"system": system, "axioms": axioms, "required_frame_properties": required},
            0.99,
        )
        return answer, [Step("Look up normal modal-system closure", f"{system}: {axioms}")]

    def _solve_system_inclusion(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        source = p.data["source"]
        target = p.data["target"]
        includes = self._SYSTEM_AXIOMS[target].issubset(self._SYSTEM_AXIOMS[source])
        answer = self._answer(
            "system_inclusion",
            f"Checked whether {source.upper()} proves every axiom guaranteed by {target.upper()}.",
            {"source": source, "target": target, "includes": includes},
            0.98,
        )
        return answer, [Step("Compare theorem/axiom closures of the two systems", str(includes))]

    def _solve_frame_system_check(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        system = p.data["system"]
        properties = self._frame_properties(p.data["relation"])
        required = sorted(self._SYSTEM_REQUIRED_PROPERTIES[system])
        missing = [name for name in required if not properties[name]]
        validates = len(missing) == 0
        answer = self._answer(
            "frame_system_check",
            f"Checked whether the frame satisfies the semantic conditions for {system.upper()}.",
            {
                "system": system,
                "validates_system": validates,
                "required_properties": required,
                "missing_properties": missing,
            },
            0.99,
        )
        return answer, [Step("Evaluate all frame conditions required by the modal system", str(answer.result))]

    def _solve_duality_check(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        lhs_ast = self._parse_formula(p.data["lhs"])
        rhs_ast = self._parse_formula(p.data["rhs"])
        lhs_normal = self._duality_normal_form(lhs_ast)
        rhs_normal = self._duality_normal_form(rhs_ast)
        holds = lhs_normal == rhs_normal
        answer = self._answer(
            "duality_check",
            "Checked modal duality by rewriting diamonds into negated boxes.",
            {
                "duality_holds": holds,
                "lhs_normal_form": self._formula_to_text(lhs_normal),
                "rhs_normal_form": self._formula_to_text(rhs_normal),
            },
            0.99,
        )
        return answer, [Step("Normalize ◇φ as ¬□¬φ and simplify double negations", str(holds))]

    def _solve_modal_depth(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        ast = self._parse_formula(p.data["formula"])
        depth = self._modal_depth(ast)
        answer = self._answer(
            "modal_depth",
            "Computed modal nesting depth.",
            {"depth": depth, "normalized_formula": self._formula_to_text(ast)},
            0.99,
        )
        return answer, [Step("Count the maximum nesting of box and diamond operators", str(depth))]

    def _solve_formula_atoms(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        ast = self._parse_formula(p.data["formula"])
        atoms = sorted(self._formula_atoms(ast))
        answer = self._answer(
            "formula_atoms",
            "Extracted propositional atoms from the modal formula.",
            {"atoms": atoms, "count": len(atoms)},
            0.99,
        )
        return answer, [Step("Traverse the syntax tree and collect atom nodes", str(atoms))]

    def _solve_model_evaluate(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        ast = self._parse_formula(p.data["formula"])
        self._validate_world(p.data["relation"], p.data["world"])
        value = self._evaluate_formula(ast, p.data["world"], p.data["relation"], p.data["valuation"])
        answer = self._answer(
            "model_evaluate",
            "Evaluated the modal formula at the selected world.",
            {"value": value, "world": p.data["world"], "normalized_formula": self._formula_to_text(ast)},
            0.99,
        )
        return answer, [Step("Apply Kripke semantics recursively at the designated world", str(value))]

    def _solve_truth_set(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        ast = self._parse_formula(p.data["formula"])
        worlds = self._truth_set(ast, p.data["relation"], p.data["valuation"])
        answer = self._answer(
            "truth_set",
            "Computed the worlds satisfying the modal formula.",
            {"worlds": worlds, "normalized_formula": self._formula_to_text(ast)},
            0.99,
        )
        return answer, [Step("Evaluate the formula at every world in the model", str(worlds))]

    def _solve_model_valid(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        ast = self._parse_formula(p.data["formula"])
        truth_set = self._truth_set(ast, p.data["relation"], p.data["valuation"])
        all_worlds = list(range(len(p.data["relation"])))
        valid = truth_set == all_worlds
        answer = self._answer(
            "model_valid",
            "Checked whether the formula is true at every world of the model.",
            {"valid": valid, "truth_set": truth_set, "counterexample_worlds": [w for w in all_worlds if w not in truth_set]},
            0.99,
        )
        return answer, [Step("Compare formula truth set with the full world set", str(valid))]

    def _solve_model_satisfiable(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        ast = self._parse_formula(p.data["formula"])
        truth_set = self._truth_set(ast, p.data["relation"], p.data["valuation"])
        satisfiable = bool(truth_set)
        answer = self._answer(
            "model_satisfiable",
            "Checked whether the formula is true at at least one world of the model.",
            {"satisfiable": satisfiable, "witness_worlds": truth_set},
            0.99,
        )
        return answer, [Step("Check whether the formula truth set is nonempty", str(satisfiable))]

    def _solve_model_counterexample(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        ast = self._parse_formula(p.data["formula"])
        truth_set = set(self._truth_set(ast, p.data["relation"], p.data["valuation"]))
        counterexamples = [world for world in range(len(p.data["relation"])) if world not in truth_set]
        answer = self._answer(
            "model_counterexample",
            "Located worlds where the formula fails.",
            {"has_counterexample": bool(counterexamples), "counterexample_worlds": counterexamples},
            0.99,
        )
        return answer, [Step("Evaluate the formula at all worlds and collect failures", str(counterexamples))]

    def _solve_model_equivalence(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        lhs = self._parse_formula(p.data["lhs"])
        rhs = self._parse_formula(p.data["rhs"])
        lhs_worlds = self._truth_set(lhs, p.data["relation"], p.data["valuation"])
        rhs_worlds = self._truth_set(rhs, p.data["relation"], p.data["valuation"])
        equivalent = lhs_worlds == rhs_worlds
        answer = self._answer(
            "model_equivalence",
            "Compared the two formulas at every world in the supplied model.",
            {"equivalent": equivalent, "lhs_truth_set": lhs_worlds, "rhs_truth_set": rhs_worlds},
            0.99,
        )
        return answer, [Step("Compare the formulas' model truth sets", str(equivalent))]

    def _solve_successors(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        self._validate_world(p.data["relation"], p.data["world"])
        successors = self._successors(p.data["relation"], p.data["world"])
        answer = self._answer(
            "successors",
            "Returned worlds accessible from the selected world.",
            {"world": p.data["world"], "successors": successors},
            0.99,
        )
        return answer, [Step("Read true entries from the selected accessibility row", str(successors))]

    def _solve_generated_submodel(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        relation = p.data["relation"]
        self._validate_world(relation, p.data["start"])
        worlds = self._reachable_worlds(relation, p.data["start"])
        subrelation = [[relation[i][j] for j in worlds] for i in worlds]
        answer = self._answer(
            "generated_submodel",
            "Computed the subframe generated by the selected world.",
            {"worlds": worlds, "relation": self._relation_to_ints(subrelation)},
            0.99,
        )
        return answer, [Step("Traverse accessibility edges from the start world", str(worlds))]

    def _solve_reflexive_closure(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        closure = self._reflexive_closure(p.data["relation"])
        answer = self._answer(
            "reflexive_closure",
            "Computed reflexive closure of the accessibility relation.",
            {"relation": self._relation_to_ints(closure)},
            0.99,
        )
        return answer, [Step("Add every diagonal pair (w,w)", str(answer.result["relation"]))]

    def _solve_transitive_closure(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        closure = self._transitive_closure(p.data["relation"])
        answer = self._answer(
            "transitive_closure",
            "Computed transitive closure of the accessibility relation.",
            {"relation": self._relation_to_ints(closure)},
            0.99,
        )
        return answer, [Step("Apply Warshall reachability closure", str(answer.result["relation"]))]

    def _solve_bisimulation_check(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        relation_pairs = self._greatest_bisimulation(
            p.data["relation1"],
            p.data["valuation1"],
            p.data["relation2"],
            p.data["valuation2"],
        )
        self._validate_world(p.data["relation1"], p.data["world1"])
        self._validate_world(p.data["relation2"], p.data["world2"])
        bisimilar = (p.data["world1"], p.data["world2"]) in relation_pairs
        pairs = [[left, right] for left, right in sorted(relation_pairs)]
        answer = self._answer(
            "bisimulation_check",
            "Computed the greatest bisimulation between two finite Kripke models.",
            {"bisimilar": bisimilar, "bisimulation_pairs": pairs},
            0.98,
        )
        return answer, [Step("Refine atom-equivalent world pairs using forth and back conditions", str(bisimilar))]

    def _solve_necessitation_check(self, p: ModalLogicProblem) -> tuple[ModalLogicAnswer, list[Step]]:
        theorem = bool(p.data["theorem"])
        answer = self._answer(
            "necessitation_check",
            "Checked whether necessitation may be applied.",
            {"applies": theorem, "theorem": theorem},
            0.99,
        )
        return answer, [Step("Necessitation permits □φ only when φ is a theorem, not a temporary assumption", str(theorem))]

    # ------------------------------------------------------------------
    # Verification mapping
    # ------------------------------------------------------------------

    def _expected_value(self, p: ModalLogicProblem) -> dict[str, Any]:
        d = p.data

        if p.kind == "definition":
            return {"key": "definition", "value": self.knowledge.get(d["topic"], self.knowledge["modal_logic"])}

        if p.kind == "kripke_frame_structure":
            return {"key": "form", "value": "(W, R)"}

        if p.kind == "kripke_model_structure":
            return {"key": "form", "value": "(W, R, V)"}

        if p.kind == "frame_properties":
            return {"key": "reflexive", "value": self._frame_properties(d["relation"])["reflexive"]}

        if p.kind == "frame_property_check":
            return {"key": "holds", "value": self._frame_properties(d["relation"])[d["property"]]}

        if p.kind == "axiom_correspondence":
            property_name = self._AXIOM_PROPERTY[d["axiom"]]
            value = True if property_name is None else self._frame_properties(d["relation"])[property_name]
            return {"key": "valid_on_frame", "value": value}

        if p.kind == "axiom_schema_check":
            value = True if d["property"] is None else d["property_value"]
            return {"key": "valid", "value": value}

        if p.kind == "system_axioms":
            return {
                "key": "axioms",
                "value": sorted(self._SYSTEM_AXIOMS[d["system"]], key=self._axiom_sort_key),
            }

        if p.kind == "system_inclusion":
            value = self._SYSTEM_AXIOMS[d["target"]].issubset(self._SYSTEM_AXIOMS[d["source"]])
            return {"key": "includes", "value": value}

        if p.kind == "frame_system_check":
            props = self._frame_properties(d["relation"])
            value = all(props[name] for name in self._SYSTEM_REQUIRED_PROPERTIES[d["system"]])
            return {"key": "validates_system", "value": value}

        if p.kind == "duality_check":
            lhs = self._duality_normal_form(self._parse_formula(d["lhs"]))
            rhs = self._duality_normal_form(self._parse_formula(d["rhs"]))
            return {"key": "duality_holds", "value": lhs == rhs}

        if p.kind == "modal_depth":
            return {"key": "depth", "value": self._modal_depth(self._parse_formula(d["formula"]))}

        if p.kind == "formula_atoms":
            return {"key": "atoms", "value": sorted(self._formula_atoms(self._parse_formula(d["formula"]))) }

        if p.kind == "model_evaluate":
            value = self._evaluate_formula(
                self._parse_formula(d["formula"]), d["world"], d["relation"], d["valuation"]
            )
            return {"key": "value", "value": value}

        if p.kind == "truth_set":
            value = self._truth_set(self._parse_formula(d["formula"]), d["relation"], d["valuation"])
            return {"key": "worlds", "value": value}

        if p.kind == "model_valid":
            truth = self._truth_set(self._parse_formula(d["formula"]), d["relation"], d["valuation"])
            return {"key": "valid", "value": truth == list(range(len(d["relation"]))) }

        if p.kind == "model_satisfiable":
            truth = self._truth_set(self._parse_formula(d["formula"]), d["relation"], d["valuation"])
            return {"key": "satisfiable", "value": bool(truth)}

        if p.kind == "model_counterexample":
            truth = set(self._truth_set(self._parse_formula(d["formula"]), d["relation"], d["valuation"]))
            return {"key": "counterexample_worlds", "value": [w for w in range(len(d["relation"])) if w not in truth]}

        if p.kind == "model_equivalence":
            lhs = self._truth_set(self._parse_formula(d["lhs"]), d["relation"], d["valuation"])
            rhs = self._truth_set(self._parse_formula(d["rhs"]), d["relation"], d["valuation"])
            return {"key": "equivalent", "value": lhs == rhs}

        if p.kind == "successors":
            return {"key": "successors", "value": self._successors(d["relation"], d["world"])}

        if p.kind == "generated_submodel":
            return {"key": "worlds", "value": self._reachable_worlds(d["relation"], d["start"])}

        if p.kind == "reflexive_closure":
            return {"key": "relation", "value": self._relation_to_ints(self._reflexive_closure(d["relation"]))}

        if p.kind == "transitive_closure":
            return {"key": "relation", "value": self._relation_to_ints(self._transitive_closure(d["relation"]))}

        if p.kind == "bisimulation_check":
            pairs = self._greatest_bisimulation(d["relation1"], d["valuation1"], d["relation2"], d["valuation2"])
            return {"key": "bisimilar", "value": (d["world1"], d["world2"]) in pairs}

        if p.kind == "necessitation_check":
            return {"key": "applies", "value": bool(d["theorem"]) }

        raise ValueError(f"No verification rule for modal logic kind: {p.kind}")

    # ------------------------------------------------------------------
    # Core modal logic and model helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_formula(text: str) -> Formula:
        return _FormulaParser(text).parse()

    @classmethod
    def _evaluate_formula(cls, formula: Formula, world: int, relation: Relation, valuation: Valuation) -> bool:
        cls._validate_relation(relation)
        cls._validate_world(relation, world)
        tag = formula[0]

        if tag == "const":
            return bool(formula[1])
        if tag == "atom":
            return world in valuation.get(formula[1], set())
        if tag == "not":
            return not cls._evaluate_formula(formula[1], world, relation, valuation)
        if tag == "and":
            return cls._evaluate_formula(formula[1], world, relation, valuation) and cls._evaluate_formula(
                formula[2], world, relation, valuation
            )
        if tag == "or":
            return cls._evaluate_formula(formula[1], world, relation, valuation) or cls._evaluate_formula(
                formula[2], world, relation, valuation
            )
        if tag == "implies":
            return (not cls._evaluate_formula(formula[1], world, relation, valuation)) or cls._evaluate_formula(
                formula[2], world, relation, valuation
            )
        if tag == "iff":
            return cls._evaluate_formula(formula[1], world, relation, valuation) == cls._evaluate_formula(
                formula[2], world, relation, valuation
            )
        if tag == "box":
            return all(cls._evaluate_formula(formula[1], successor, relation, valuation) for successor in cls._successors(relation, world))
        if tag == "diamond":
            return any(cls._evaluate_formula(formula[1], successor, relation, valuation) for successor in cls._successors(relation, world))

        raise ValueError(f"Unknown formula node: {tag}")

    @classmethod
    def _truth_set(cls, formula: Formula, relation: Relation, valuation: Valuation) -> list[int]:
        cls._validate_relation(relation)
        return [world for world in range(len(relation)) if cls._evaluate_formula(formula, world, relation, valuation)]

    @classmethod
    def _modal_depth(cls, formula: Formula) -> int:
        tag = formula[0]
        if tag in {"atom", "const"}:
            return 0
        if tag == "not":
            return cls._modal_depth(formula[1])
        if tag in {"box", "diamond"}:
            return 1 + cls._modal_depth(formula[1])
        if tag in {"and", "or", "implies", "iff"}:
            return max(cls._modal_depth(formula[1]), cls._modal_depth(formula[2]))
        raise ValueError(f"Unknown formula node: {tag}")

    @classmethod
    def _formula_atoms(cls, formula: Formula) -> set[str]:
        tag = formula[0]
        if tag == "atom":
            return {formula[1]}
        if tag == "const":
            return set()
        if tag in {"not", "box", "diamond"}:
            return cls._formula_atoms(formula[1])
        if tag in {"and", "or", "implies", "iff"}:
            return cls._formula_atoms(formula[1]) | cls._formula_atoms(formula[2])
        raise ValueError(f"Unknown formula node: {tag}")

    @classmethod
    def _duality_normal_form(cls, formula: Formula) -> Formula:
        tag = formula[0]
        if tag in {"atom", "const"}:
            return formula
        if tag == "not":
            return cls._simplify_formula(("not", cls._duality_normal_form(formula[1])))
        if tag == "box":
            return ("box", cls._duality_normal_form(formula[1]))
        if tag == "diamond":
            child = cls._duality_normal_form(formula[1])
            return cls._simplify_formula(("not", ("box", ("not", child))))
        if tag in {"and", "or", "implies", "iff"}:
            return (
                tag,
                cls._duality_normal_form(formula[1]),
                cls._duality_normal_form(formula[2]),
            )
        raise ValueError(f"Unknown formula node: {tag}")

    @classmethod
    def _simplify_formula(cls, formula: Formula) -> Formula:
        tag = formula[0]
        if tag == "not":
            child = cls._simplify_formula(formula[1])
            if child[0] == "not":
                return cls._simplify_formula(child[1])
            if child == ("const", True):
                return ("const", False)
            if child == ("const", False):
                return ("const", True)
            return ("not", child)
        if tag in {"box", "diamond"}:
            return (tag, cls._simplify_formula(formula[1]))
        if tag in {"and", "or", "implies", "iff"}:
            return (tag, cls._simplify_formula(formula[1]), cls._simplify_formula(formula[2]))
        return formula

    @classmethod
    def _formula_to_text(cls, formula: Formula) -> str:
        tag = formula[0]
        if tag == "atom":
            return formula[1]
        if tag == "const":
            return "true" if formula[1] else "false"
        if tag == "not":
            child = cls._formula_to_text(formula[1])
            return f"not {child}" if formula[1][0] in {"atom", "const", "box", "diamond", "not"} else f"not ({child})"
        if tag == "box":
            child = cls._formula_to_text(formula[1])
            return f"box {child}" if formula[1][0] in {"atom", "const", "box", "diamond", "not"} else f"box ({child})"
        if tag == "diamond":
            child = cls._formula_to_text(formula[1])
            return f"diamond {child}" if formula[1][0] in {"atom", "const", "box", "diamond", "not"} else f"diamond ({child})"
        operator = {"and": "and", "or": "or", "implies": "implies", "iff": "iff"}[tag]
        return f"({cls._formula_to_text(formula[1])} {operator} {cls._formula_to_text(formula[2])})"

    @classmethod
    def _frame_properties(cls, relation: Relation) -> dict[str, bool]:
        cls._validate_relation(relation)
        n = len(relation)

        reflexive = all(relation[i][i] for i in range(n))
        irreflexive = all(not relation[i][i] for i in range(n))
        serial = all(any(relation[i][j] for j in range(n)) for i in range(n))
        symmetric = all((not relation[i][j]) or relation[j][i] for i in range(n) for j in range(n))
        antisymmetric = all(i == j or not (relation[i][j] and relation[j][i]) for i in range(n) for j in range(n))
        transitive = all(
            (not (relation[i][j] and relation[j][k])) or relation[i][k]
            for i in range(n)
            for j in range(n)
            for k in range(n)
        )
        euclidean = all(
            (not (relation[i][j] and relation[i][k])) or relation[j][k]
            for i in range(n)
            for j in range(n)
            for k in range(n)
        )
        universal = all(relation[i][j] for i in range(n) for j in range(n))

        return {
            "reflexive": reflexive,
            "irreflexive": irreflexive,
            "serial": serial,
            "symmetric": symmetric,
            "antisymmetric": antisymmetric,
            "transitive": transitive,
            "euclidean": euclidean,
            "preorder": reflexive and transitive,
            "equivalence": reflexive and symmetric and transitive,
            "universal": universal,
        }

    @classmethod
    def _greatest_bisimulation(
        cls,
        relation1: Relation,
        valuation1: Valuation,
        relation2: Relation,
        valuation2: Valuation,
    ) -> set[tuple[int, int]]:
        cls._validate_relation(relation1)
        cls._validate_relation(relation2)
        atoms = sorted(set(valuation1) | set(valuation2))

        candidates: set[tuple[int, int]] = {
            (left, right)
            for left in range(len(relation1))
            for right in range(len(relation2))
            if all((left in valuation1.get(atom, set())) == (right in valuation2.get(atom, set())) for atom in atoms)
        }

        changed = True
        while changed:
            changed = False
            for pair in list(candidates):
                left, right = pair
                left_successors = cls._successors(relation1, left)
                right_successors = cls._successors(relation2, right)

                forth = all(any((left_next, right_next) in candidates for right_next in right_successors) for left_next in left_successors)
                back = all(any((left_next, right_next) in candidates for left_next in left_successors) for right_next in right_successors)

                if not (forth and back):
                    candidates.remove(pair)
                    changed = True
        return candidates

    @staticmethod
    def _successors(relation: Relation, world: int) -> list[int]:
        return [index for index, accessible in enumerate(relation[world]) if accessible]

    @classmethod
    def _reachable_worlds(cls, relation: Relation, start: int) -> list[int]:
        cls._validate_relation(relation)
        cls._validate_world(relation, start)
        seen = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for successor in cls._successors(relation, current):
                if successor not in seen:
                    seen.add(successor)
                    stack.append(successor)
        return sorted(seen)

    @classmethod
    def _reflexive_closure(cls, relation: Relation) -> Relation:
        cls._validate_relation(relation)
        closure = [row[:] for row in relation]
        for index in range(len(closure)):
            closure[index][index] = True
        return closure

    @classmethod
    def _transitive_closure(cls, relation: Relation) -> Relation:
        cls._validate_relation(relation)
        closure = [row[:] for row in relation]
        n = len(closure)
        for middle in range(n):
            for source in range(n):
                if closure[source][middle]:
                    for target in range(n):
                        closure[source][target] = closure[source][target] or (
                            closure[source][middle] and closure[middle][target]
                        )
        return closure

    @staticmethod
    def _relation_to_ints(relation: Relation) -> list[list[int]]:
        return [[1 if value else 0 for value in row] for row in relation]

    @staticmethod
    def _validate_relation(relation: Relation) -> None:
        if not relation:
            raise ValueError("Accessibility relation matrix cannot be empty.")
        n = len(relation)
        if any(len(row) != n for row in relation):
            raise ValueError("Accessibility relation must be a square matrix.")

    @classmethod
    def _validate_world(cls, relation: Relation, world: int) -> None:
        cls._validate_relation(relation)
        if world < 0 or world >= len(relation):
            raise ValueError(f"World index {world} is outside 0..{len(relation) - 1}.")

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(text: str) -> str:
        normalized = (
            text.lower()
            .replace("modal-logic", "modal logic")
            .replace("kripke-frame", "kripke frame")
            .replace("kripke-model", "kripke model")
            .replace("counter-model", "counterexample")
            .replace("countermodel", "counterexample")
            .replace("bisimilar", "bisimulation check")
        )
        return " ".join(normalized.strip().split())

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _mk(kind: str, raw_query: str, data: dict[str, Any]) -> dict[str, Any]:
        return {"kind": kind, "raw_query": raw_query, "data": data}

    @staticmethod
    def _coerce(problem: dict[str, Any] | ModalLogicProblem) -> ModalLogicProblem:
        if isinstance(problem, ModalLogicProblem):
            return problem
        return ModalLogicProblem(
            kind=problem.get("kind", ""),
            raw_query=problem.get("raw_query", problem.get("raw", "")),
            data=dict(problem.get("data", {})),
        )

    @staticmethod
    def _find_label(raw: str, label: str, start: int = 0) -> int:
        match = re.search(rf"(?<!\w){re.escape(label)}(?!\w)", raw[start:], flags=re.IGNORECASE)
        return -1 if not match else start + match.start()

    @staticmethod
    def _find_all_labels(raw: str, label: str) -> list[int]:
        return [
            match.start()
            for match in re.finditer(rf"(?<!\w){re.escape(label)}(?!\w)", raw, flags=re.IGNORECASE)
        ]

    @classmethod
    def _extract_text_between(cls, raw: str, start_label: str, end_labels: Sequence[str]) -> str:
        start = cls._find_label(raw, start_label)
        if start == -1:
            raise ValueError(f"Missing label: {start_label}")
        content_start = start + len(start_label)
        ends = [cls._find_label(raw, label, content_start) for label in end_labels]
        ends = [position for position in ends if position != -1]
        content_end = min(ends) if ends else len(raw)
        text = raw[content_start:content_end].strip()
        if not text:
            raise ValueError(f"No content found after {start_label}.")
        return text

    @classmethod
    def _extract_text_after_label(cls, raw: str, label: str) -> str:
        start = cls._find_label(raw, label)
        if start == -1:
            raise ValueError(f"Missing label: {label}")
        text = raw[start + len(label):].strip()
        if not text:
            raise ValueError(f"No content found after {label}.")
        return text

    @classmethod
    def _extract_formula_between(
        cls,
        raw: str,
        start_labels: Sequence[str],
        end_labels: Sequence[str],
    ) -> str:
        starts: list[tuple[int, str]] = []
        for label in start_labels:
            positions = cls._find_all_labels(raw, label)
            starts.extend((position, label) for position in positions)
        if not starts:
            return ""
        position, label = max(starts, key=lambda item: item[0])
        content_start = position + len(label)
        ends = [cls._find_label(raw, end, content_start) for end in end_labels]
        ends = [end for end in ends if end != -1]
        content_end = min(ends) if ends else len(raw)
        return raw[content_start:content_end].strip()

    @classmethod
    def _extract_formula_after(cls, raw: str, start_labels: Sequence[str]) -> str:
        starts: list[tuple[int, str]] = []
        for label in start_labels:
            positions = cls._find_all_labels(raw, label)
            starts.extend((position, label) for position in positions)
        if not starts:
            return ""
        position, label = max(starts, key=lambda item: item[0])
        return raw[position + len(label):].strip()

    @classmethod
    def _extract_relation_after(cls, raw: str, label: str) -> Relation:
        return cls._parse_relation_matrix(cls._extract_text_after_label(raw, label))

    @classmethod
    def _parse_relation_matrix(cls, text: str) -> Relation:
        rows = [row.strip() for row in text.strip().split(";") if row.strip()]
        if not rows:
            raise ValueError("No accessibility relation matrix found.")
        matrix: Relation = []
        for row in rows:
            values = re.findall(r"-?\d+(?:\.\d+)?", row)
            if not values:
                raise ValueError("Each accessibility row must contain numeric entries.")
            matrix.append([float(value) != 0.0 for value in values])
        cls._validate_relation(matrix)
        return matrix

    @classmethod
    def _parse_valuation(cls, text: str, world_count: int) -> Valuation:
        valuation: Valuation = {}
        assignment_pattern = re.compile(
            r"([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*(\{[^}]*\}|[01](?:[\s,]+[01])*)",
            flags=re.IGNORECASE,
        )
        matches = list(assignment_pattern.finditer(text))
        if not matches:
            raise ValueError(
                "Valuation must use assignments such as 'p:1,0,1; q:{1,2}'."
            )

        for match in matches:
            atom = match.group(1).lower()
            payload = match.group(2).strip()
            if payload.startswith("{"):
                indices = [int(value) for value in re.findall(r"\d+", payload)]
                if any(index < 0 or index >= world_count for index in indices):
                    raise ValueError(f"Valuation for {atom} contains an invalid world index.")
                valuation[atom] = set(indices)
            else:
                bits = [int(value) for value in re.findall(r"[01]", payload)]
                if len(bits) != world_count:
                    raise ValueError(
                        f"Valuation vector for {atom} has length {len(bits)}; expected {world_count}."
                    )
                valuation[atom] = {index for index, bit in enumerate(bits) if bit == 1}
        return valuation

    @staticmethod
    def _extract_number_after(query: str, anchors: Sequence[str], default: float | None = None) -> float:
        number = r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?"
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(
                rf"(?<!\w){re.escape(anchor)}(?!\w)\s*(?:=|is|:)?\s*({number})",
                query,
                flags=re.IGNORECASE,
            )
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {tuple(anchors)}.")

    @staticmethod
    def _extract_optional_bool_after(
        query: str,
        anchors: Sequence[str],
        default: bool | None = None,
    ) -> bool | None:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(
                rf"(?<!\w){re.escape(anchor)}(?!\w)\s*(?:=|is|:)?\s*(true|false|yes|no|1|0)",
                query,
                flags=re.IGNORECASE,
            )
            if match:
                return match.group(1).lower() in {"true", "yes", "1"}
        return default

    @staticmethod
    def _extract_word_after(raw: str, anchors: Sequence[str], default: str = "") -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(
                rf"(?<!\w){re.escape(anchor)}(?!\w)\s*(?:=|is|:)?\s*([A-Za-z0-9_]+)",
                raw,
                flags=re.IGNORECASE,
            )
            if match:
                return match.group(1).lower()
        return default

    @staticmethod
    def _extract_last_word_after(raw: str, anchors: Sequence[str], default: str = "") -> str:
        matches: list[tuple[int, str]] = []
        for anchor in anchors:
            for match in re.finditer(
                rf"(?<!\w){re.escape(anchor)}(?!\w)\s*(?:=|is|:)?\s*([A-Za-z0-9_]+)",
                raw,
                flags=re.IGNORECASE,
            ):
                matches.append((match.start(), match.group(1).lower()))
        return max(matches, key=lambda item: item[0])[1] if matches else default

    @staticmethod
    def _extract_duality_pair(query: str) -> dict[str, str]:
        normalized = " ".join(
            query.lower()
            .replace("◇", " diamond ")
            .replace("□", " box ")
            .replace("¬", " not ")
            .replace("~", " not ")
            .replace("!", " not ")
            .split()
        )
        patterns = [
            (r"diamond\s+(.+?)\s+(?:equivalent|iff|<->)\s+not\s+box\s+not\s+(.+)", "diamond", "not_box_not"),
            (r"box\s+(.+?)\s+(?:equivalent|iff|<->)\s+not\s+diamond\s+not\s+(.+)", "box", "not_diamond_not"),
        ]
        for pattern, left_type, right_type in patterns:
            match = re.search(pattern, normalized)
            if match and match.group(1).strip() == match.group(2).strip():
                atom = match.group(1).strip()
                if left_type == "diamond":
                    return {"lhs": f"diamond {atom}", "rhs": f"not box not {atom}"}
                return {"lhs": f"box {atom}", "rhs": f"not diamond not {atom}"}
        return {"lhs": "", "rhs": ""}

    @classmethod
    def _detect_topic(cls, query: str) -> str:
        mapping = {
            "modal logic": "modal_logic",
            "kripke frame": "kripke_frame",
            "kripke model": "kripke_model",
            "accessibility": "accessibility_relation",
            "valuation": "valuation",
            "validity": "validity",
            "satisfiability": "satisfiability",
            "bisimulation": "bisimulation",
            "necessitation": "necessitation",
            "duality": "modal_duality",
            "axiom k": "axiom_k",
            "axiom d": "axiom_d",
            "axiom t": "axiom_t",
            "axiom b": "axiom_b",
            "axiom 4": "axiom_4",
            "axiom 5": "axiom_5",
            "s4": "system_s4",
            "s5": "system_s5",
            "serial": "serial_frame",
            "reflexive": "reflexive_frame",
            "symmetric": "symmetric_frame",
            "transitive": "transitive_frame",
            "euclidean": "euclidean_frame",
        }
        for phrase, topic in mapping.items():
            if phrase in query:
                return topic
        return "modal_logic"

    @staticmethod
    def _detect_direct_property_query(query: str) -> str | None:
        mapping = {
            "reflexive check": "reflexive",
            "serial check": "serial",
            "symmetric check": "symmetric",
            "transitive check": "transitive",
            "euclidean check": "euclidean",
            "antisymmetric check": "antisymmetric",
            "equivalence frame check": "equivalence",
            "preorder check": "preorder",
        }
        for phrase, property_name in mapping.items():
            if phrase in query:
                return property_name
        return None

    @staticmethod
    def _normalize_property(value: str) -> str:
        aliases = {
            "reflexive": "reflexive",
            "irreflexive": "irreflexive",
            "serial": "serial",
            "symmetric": "symmetric",
            "antisymmetric": "antisymmetric",
            "transitive": "transitive",
            "euclidean": "euclidean",
            "preorder": "preorder",
            "equivalence": "equivalence",
            "universal": "universal",
        }
        key = value.lower().replace("-", "_")
        if key not in aliases:
            raise ValueError(f"Unknown frame property: {value}")
        return aliases[key]

    @classmethod
    def _normalize_system(cls, value: str) -> str:
        key = value.lower().replace("-", "").replace("_", "")
        aliases = {
            "k": "k",
            "d": "d",
            "kd": "d",
            "t": "t",
            "kt": "t",
            "b": "b",
            "k4": "k4",
            "k5": "k5",
            "kd45": "kd45",
            "s4": "s4",
            "s5": "s5",
        }
        if key not in aliases:
            raise ValueError(f"Unknown modal system: {value}")
        return aliases[key]

    @classmethod
    def _normalize_axiom(cls, value: str) -> str:
        key = value.lower().replace("axiom", "").replace("_", "").strip()
        aliases = {
            "k": "k",
            "d": "d",
            "t": "t",
            "b": "b",
            "4": "4",
            "5": "5",
        }
        if key not in aliases:
            raise ValueError(f"Unknown modal axiom: {value}")
        return aliases[key]

    @staticmethod
    def _axiom_sort_key(value: str) -> tuple[int, str]:
        order = {"k": 0, "d": 1, "t": 2, "b": 3, "4": 4, "5": 5}
        return order.get(value, 99), value

    @classmethod
    def _answer(
        cls,
        topic: str,
        conclusion: str,
        result: dict[str, Any],
        confidence: float,
    ) -> ModalLogicAnswer:
        return ModalLogicAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Finite Kripke models use worlds indexed 0 through n-1.",
                "Accessibility matrices use nonzero entries for accessible pairs.",
                "Missing propositional atoms in a valuation are false at every world.",
                "Box is vacuously true at worlds with no successors; diamond is false there.",
                "System inclusion is computed from the standard normal modal-system axiom closure encoded by this expert.",
            ],
            checks=[
                "Finite relations, valuations, and world indices are validated before semantic evaluation.",
                "Verification independently recomputes the primary deterministic result.",
            ],
            confidence=confidence,
            next_steps=[
                "Ask for canonical models, filtration, tableaux, correspondence theory, dynamic logic, temporal logic, or proof-system derivations."
            ],
        )

    @classmethod
    def _nested_equal(cls, actual: Any, expected: Any) -> bool:
        if isinstance(expected, list):
            return isinstance(actual, list) and len(actual) == len(expected) and all(
                cls._nested_equal(a, e) for a, e in zip(actual, expected)
            )
        if isinstance(expected, dict):
            return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
                cls._nested_equal(actual[key], expected[key]) for key in expected
            )
        return actual == expected

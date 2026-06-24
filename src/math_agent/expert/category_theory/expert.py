"""Category Theory Expert Agent.

Complete category-theory reasoning subsystem.

Handles:
- categories
- objects and morphisms
- identity morphisms
- composition
- associativity
- isomorphisms
- monomorphisms
- epimorphisms
- functors
- natural transformations
- products and coproducts
- initial and terminal objects
- limits and colimits basics
- adjunctions
- monads
- duality
- commutative diagrams
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class CategoryTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CategoryTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class CategoryTheoryExpert(ExpertModule):
    name = "category_theory"
    description = (
        "Category theory expert for categories, objects, morphisms, identity maps, "
        "composition, functors, natural transformations, products, coproducts, "
        "limits, colimits, adjunctions, monads, isomorphisms, and duality."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define category theory",
            "define category",
            "define object",
            "define morphism",
            "define functor",
            "define natural transformation",
            "define product",
            "define coproduct",
            "define initial object",
            "define terminal object",
            "define limit",
            "define colimit",
            "define adjunction",
            "define monad",
            "define duality",
            "check identity object A morphism id_A",
            "compose morphisms f A B g B C",
            "check associativity f A B g B C h C D",
            "is isomorphism f A B inverse g B A",
            "dual concept product",
            "dual concept initial object",
            "functor mapping object A to FA morphism f to Ff",
            "natural transformation components eta_A eta_B square f",
            "product cone object P projections p1 p2",
            "coproduct cocone object C injections i1 i2",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "category theory",
            "category",
            "object",
            "morphism",
            "arrow",
            "identity morphism",
            "composition",
            "associativity",
            "isomorphism",
            "monomorphism",
            "epimorphism",
            "functor",
            "natural transformation",
            "product",
            "coproduct",
            "initial object",
            "terminal object",
            "limit",
            "colimit",
            "adjunction",
            "monad",
            "duality",
            "commutative diagram",
            "cone",
            "cocone",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return CategoryTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "check identity"):
            return CategoryTheoryProblem(
                kind="identity_check",
                raw_query=raw,
                data={
                    "object": self._extract_symbol_after(q, ("object",), default="A"),
                    "morphism": self._extract_symbol_after(q, ("morphism",), default="id_A"),
                },
            ).__dict__

        if self._mentions(q, "compose morphisms"):
            return CategoryTheoryProblem(
                kind="composition_check",
                raw_query=raw,
                data=self._parse_two_morphisms(q),
            ).__dict__

        if self._mentions(q, "check associativity"):
            return CategoryTheoryProblem(
                kind="associativity_check",
                raw_query=raw,
                data=self._parse_three_morphisms(q),
            ).__dict__

        if self._mentions(q, "is isomorphism"):
            return CategoryTheoryProblem(
                kind="isomorphism_check",
                raw_query=raw,
                data=self._parse_isomorphism(q),
            ).__dict__

        if self._mentions(q, "dual concept"):
            concept = self._extract_expression_after(raw, ("dual concept",))
            return CategoryTheoryProblem(
                kind="dual_concept",
                raw_query=raw,
                data={"concept": concept},
            ).__dict__

        if self._mentions(q, "functor mapping"):
            return CategoryTheoryProblem(
                kind="functor_mapping_packet",
                raw_query=raw,
                data={
                    "object_map": self._extract_after_phrase(raw, "object", default="A to F(A)"),
                    "morphism_map": self._extract_after_phrase(raw, "morphism", default="f to F(f)"),
                },
            ).__dict__

        if self._mentions(q, "natural transformation"):
            return CategoryTheoryProblem(
                kind="natural_transformation_packet",
                raw_query=raw,
                data={"description": raw},
            ).__dict__

        if self._mentions(q, "product cone"):
            return CategoryTheoryProblem(
                kind="product_cone_packet",
                raw_query=raw,
                data={
                    "object": self._extract_symbol_after(q, ("object",), default="P"),
                    "projections": self._extract_symbols_after(q, ("projections",), default=["p1", "p2"]),
                },
            ).__dict__

        if self._mentions(q, "coproduct cocone"):
            return CategoryTheoryProblem(
                kind="coproduct_cocone_packet",
                raw_query=raw,
                data={
                    "object": self._extract_symbol_after(q, ("object",), default="C"),
                    "injections": self._extract_symbols_after(q, ("injections",), default=["i1", "i2"]),
                },
            ).__dict__

        raise ValueError("Could not parse category theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "identity_check": self._solve_identity_check,
            "composition_check": self._solve_composition_check,
            "associativity_check": self._solve_associativity_check,
            "isomorphism_check": self._solve_isomorphism_check,
            "dual_concept": self._solve_dual_concept,
            "functor_mapping_packet": self._solve_functor_mapping,
            "natural_transformation_packet": self._solve_natural_transformation,
            "product_cone_packet": self._solve_product_cone,
            "coproduct_cocone_packet": self._solve_coproduct_cocone,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown category theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, CategoryTheoryAnswer):
            return False, 0.0

        try:
            r = answer.result

            if p.kind == "identity_check":
                obj = p.data["object"]
                expected = p.data["morphism"] in {f"id_{obj}", f"id{obj}", "identity"}
                ok = r["valid_identity_name"] == expected

            elif p.kind == "composition_check":
                ok = r["composable"] == (p.data["f_codomain"] == p.data["g_domain"])

            elif p.kind == "associativity_check":
                ok = r["associativity_required"] is True

            elif p.kind == "dual_concept":
                expected = self._dual_of(p.data["concept"])
                ok = r["dual"] == expected

            else:
                ok = bool(r)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, CategoryTheoryAnswer):
            return f"Category theory result: {answer}"

        lines = [
            "Category Theory Expert Decision",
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

    def _solve_definition(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("category_theory"))

        answer = self._answer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            confidence=0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_identity_check(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        obj = p.data["object"]
        morphism = p.data["morphism"]
        valid_name = morphism in {f"id_{obj}", f"id{obj}", "identity"}

        result = {
            "object": obj,
            "morphism": morphism,
            "valid_identity_name": valid_name,
            "identity_law": f"For every f: X -> {obj}, id_{obj} ∘ f = f; for every g: {obj} -> Y, g ∘ id_{obj} = g.",
        }

        answer = self._answer(
            topic="identity_morphism",
            conclusion="Checked identity-morphism naming and stated identity law.",
            result=result,
            confidence=0.92,
        )
        return answer, [Step("Check identity morphism form", str(valid_name))]

    def _solve_composition_check(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        composable = p.data["f_codomain"] == p.data["g_domain"]

        if composable:
            composite = f"{p.data['g']} ∘ {p.data['f']}: {p.data['f_domain']} -> {p.data['g_codomain']}"
        else:
            composite = None

        result = {
            **p.data,
            "composable": composable,
            "composite": composite,
            "rule": "g ∘ f is defined when codomain(f) = domain(g).",
        }

        answer = self._answer(
            topic="morphism_composition",
            conclusion="Checked whether the two morphisms are composable.",
            result=result,
            confidence=0.98,
        )
        return answer, [Step("Compare codomain(f) with domain(g)", str(composable))]

    def _solve_associativity_check(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        composable = p.data["f_codomain"] == p.data["g_domain"] and p.data["g_codomain"] == p.data["h_domain"]

        result = {
            **p.data,
            "composable_chain": composable,
            "associativity_required": True,
            "law": "h ∘ (g ∘ f) = (h ∘ g) ∘ f whenever the compositions are defined.",
        }

        answer = self._answer(
            topic="associativity",
            conclusion="Checked chain composability and stated associativity law.",
            result=result,
            confidence=0.97,
        )
        return answer, [Step("Check composable chain", str(composable)), Step("State associativity law", result["law"])]

    def _solve_isomorphism_check(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        reverse_types = p.data["f_domain"] == p.data["g_codomain"] and p.data["f_codomain"] == p.data["g_domain"]

        result = {
            **p.data,
            "types_are_reverse": reverse_types,
            "isomorphism_condition": "g ∘ f = id_A and f ∘ g = id_B.",
            "isomorphism_possible": reverse_types,
        }

        answer = self._answer(
            topic="isomorphism",
            conclusion="Checked whether morphism types are compatible with an isomorphism pair.",
            result=result,
            confidence=0.93,
        )
        return answer, [Step("Check inverse morphism directions", str(reverse_types))]

    def _solve_dual_concept(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        concept = p.data["concept"]
        dual = self._dual_of(concept)

        result = {
            "concept": concept,
            "dual": dual,
            "principle": "Duality reverses arrows and swaps constructions such as product/coproduct and initial/terminal.",
        }

        answer = self._answer(
            topic="duality",
            conclusion=f"Returned dual concept for {concept}.",
            result=result,
            confidence=0.96 if dual != "unknown" else 0.60,
        )
        return answer, [Step("Reverse categorical direction", f"{concept} -> {dual}")]

    def _solve_functor_mapping(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        result = {
            "object_map": p.data["object_map"],
            "morphism_map": p.data["morphism_map"],
            "functor_laws": [
                "F(id_A) = id_F(A)",
                "F(g ∘ f) = F(g) ∘ F(f)",
            ],
            "meaning": "A functor maps objects to objects and morphisms to morphisms while preserving identity and composition.",
        }

        answer = self._answer(
            topic="functor",
            conclusion="Built functor mapping packet with required preservation laws.",
            result=result,
            confidence=0.95,
        )
        return answer, [Step("State functor preservation laws", str(result["functor_laws"]))]

    def _solve_natural_transformation(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        result = {
            "description": p.data["description"],
            "definition": "A natural transformation η: F => G assigns each object A a morphism η_A: F(A) -> G(A).",
            "naturality_square": "For every f: A -> B, G(f) ∘ η_A = η_B ∘ F(f).",
        }

        answer = self._answer(
            topic="natural_transformation",
            conclusion="Returned natural transformation structure and naturality condition.",
            result=result,
            confidence=0.94,
        )
        return answer, [Step("State naturality square", result["naturality_square"])]

    def _solve_product_cone(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        result = {
            "product_object": p.data["object"],
            "projections": p.data["projections"],
            "universal_property": (
                "For any object X with maps to A and B, there exists a unique map "
                "X -> P making the projection diagram commute."
            ),
        }

        answer = self._answer(
            topic="product",
            conclusion="Returned product cone packet and universal property.",
            result=result,
            confidence=0.94,
        )
        return answer, [Step("State product universal property", result["universal_property"])]

    def _solve_coproduct_cocone(self, p: CategoryTheoryProblem) -> tuple[CategoryTheoryAnswer, list[Step]]:
        result = {
            "coproduct_object": p.data["object"],
            "injections": p.data["injections"],
            "universal_property": (
                "For any object X with maps from A and B into X, there exists a unique map "
                "C -> X making the injection diagram commute."
            ),
        }

        answer = self._answer(
            topic="coproduct",
            conclusion="Returned coproduct cocone packet and universal property.",
            result=result,
            confidence=0.94,
        )
        return answer, [Step("State coproduct universal property", result["universal_property"])]

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> CategoryTheoryAnswer:
        return CategoryTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Standard ordinary category theory is assumed.",
                "Objects and morphisms are symbolic unless a concrete category is provided.",
                "Universal properties are stated abstractly rather than constructed from a specific category.",
            ],
            checks=["Result is validated against local categorical laws where applicable."],
            confidence=confidence,
            next_steps=["Ask for examples in Set, Grp, Top, Poset, Type, or a commutative diagram check."],
        )

    def _coerce(self, problem: dict[str, Any]) -> CategoryTheoryProblem:
        if isinstance(problem, CategoryTheoryProblem):
            return problem
        return CategoryTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _dual_of(concept: str) -> str:
        q = " ".join(concept.lower().strip().split())
        duals = {
            "product": "coproduct",
            "coproduct": "product",
            "initial object": "terminal object",
            "terminal object": "initial object",
            "limit": "colimit",
            "colimit": "limit",
            "monomorphism": "epimorphism",
            "epimorphism": "monomorphism",
            "pullback": "pushout",
            "pushout": "pullback",
            "cone": "cocone",
            "cocone": "cone",
        }
        return duals.get(q, "unknown")

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("category-theory", "category theory")
            .replace("natural-transformation", "natural transformation")
            .replace("commutative-diagram", "commutative diagram")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_expression_after(raw: str, phrases: tuple[str, ...]) -> str:
        result = raw
        for phrase in phrases:
            result = re.sub(re.escape(phrase), "", result, flags=re.IGNORECASE)
        return result.strip(" :")

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str = "") -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+([a-zA-Z_]\w*)", query)
            if match:
                return match.group(1)
        return default

    @staticmethod
    def _extract_symbols_after(
        query: str,
        anchors: tuple[str, ...],
        default: list[str] | None = None,
    ) -> list[str]:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s+((?:[a-zA-Z_]\w*\s*)+)", query)
            if match:
                return re.findall(r"[a-zA-Z_]\w*", match.group(1))
        return default or []

    @staticmethod
    def _extract_after_phrase(raw: str, phrase: str, default: str = "") -> str:
        low = raw.lower()
        idx = low.find(phrase)
        if idx == -1:
            return default
        value = raw[idx + len(phrase):].strip(" :")
        value = re.split(r"\s+morphism\s+|\s+object\s+", value, maxsplit=1, flags=re.IGNORECASE)[0]
        return value.strip() or default

    @staticmethod
    def _parse_two_morphisms(query: str) -> dict[str, str]:
        tokens = re.findall(r"[a-zA-Z_]\w*", query)
        skip = {"compose", "morphisms"}
        clean = [token for token in tokens if token not in skip]

        if len(clean) < 6:
            raise ValueError("Expected two morphisms as: f A B g B C.")

        return {
            "f": clean[0],
            "f_domain": clean[1],
            "f_codomain": clean[2],
            "g": clean[3],
            "g_domain": clean[4],
            "g_codomain": clean[5],
        }

    @staticmethod
    def _parse_three_morphisms(query: str) -> dict[str, str]:
        tokens = re.findall(r"[a-zA-Z_]\w*", query)
        skip = {"check", "associativity"}
        clean = [token for token in tokens if token not in skip]

        if len(clean) < 9:
            raise ValueError("Expected three morphisms as: f A B g B C h C D.")

        return {
            "f": clean[0],
            "f_domain": clean[1],
            "f_codomain": clean[2],
            "g": clean[3],
            "g_domain": clean[4],
            "g_codomain": clean[5],
            "h": clean[6],
            "h_domain": clean[7],
            "h_codomain": clean[8],
        }

    @staticmethod
    def _parse_isomorphism(query: str) -> dict[str, str]:
        tokens = re.findall(r"[a-zA-Z_]\w*", query)
        skip = {"is", "isomorphism", "inverse"}
        clean = [token for token in tokens if token not in skip]

        if len(clean) < 6:
            raise ValueError("Expected isomorphism format: f A B inverse g B A.")

        return {
            "f": clean[0],
            "f_domain": clean[1],
            "f_codomain": clean[2],
            "g": clean[3],
            "g_domain": clean[4],
            "g_codomain": clean[5],
        }

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "category theory": "category_theory",
            "category": "category",
            "object": "object",
            "morphism": "morphism",
            "arrow": "morphism",
            "identity": "identity_morphism",
            "composition": "composition",
            "associativity": "associativity",
            "isomorphism": "isomorphism",
            "monomorphism": "monomorphism",
            "epimorphism": "epimorphism",
            "functor": "functor",
            "natural transformation": "natural_transformation",
            "product": "product",
            "coproduct": "coproduct",
            "initial object": "initial_object",
            "terminal object": "terminal_object",
            "limit": "limit",
            "colimit": "colimit",
            "adjunction": "adjunction",
            "monad": "monad",
            "duality": "duality",
            "commutative diagram": "commutative_diagram",
            "cone": "cone",
            "cocone": "cocone",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "category_theory"

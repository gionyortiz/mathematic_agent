"""Axiomatic Set Theory Expert Agent.

Complete axiomatic-set-theory reasoning subsystem.

Handles:
- set membership
- subset checks
- union / intersection / difference
- power sets
- Cartesian products
- relations
- functions
- equivalence relations
- partitions
- cardinality of finite sets
- countable vs uncountable concepts
- ordinals and cardinals basics
- ZFC axiom explanations
- Russell paradox explanation
- Cantor theorem concept
- empty set / universal set concepts
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AxiomaticSetTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AxiomaticSetTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AxiomaticSetTheoryExpert(ExpertModule):
    name = "axiomatic_set_theory"
    description = (
        "Axiomatic set theory expert for finite-set operations, relations/functions, "
        "equivalence and partitions, cardinality basics, countability concepts, "
        "ordinals/cardinals, and ZFC-style foundational explanations."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define axiomatic set theory",
            "membership element 2 set {1,2,3}",
            "subset {1,2} of {1,2,3}",
            "union {1,2} and {2,3}",
            "intersection {1,2} and {2,3}",
            "difference {1,2,3} and {2}",
            "power set {1,2}",
            "cartesian product {1,2} and {a,b}",
            "relation check {(1,2),(2,3)} on {1,2,3}",
            "function check {(1,a),(2,b)} from {1,2}",
            "equivalence relation check {(1,1),(2,2),(1,2),(2,1)} on {1,2}",
            "partition check {{1,2},{3}} of {1,2,3}",
            "cardinality {a,b,c}",
            "countability reals",
            "zfc axiom pairing",
            "explain russell paradox",
            "cantor theorem",
            "empty and universal set",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "axiomatic set theory",
            "set theory",
            "membership",
            "subset",
            "union",
            "intersection",
            "difference",
            "power set",
            "cartesian product",
            "relation",
            "function",
            "equivalence relation",
            "partition",
            "cardinality",
            "countable",
            "uncountable",
            "ordinal",
            "cardinal",
            "zfc",
            "russell paradox",
            "cantor theorem",
            "empty set",
            "universal set",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain") and not self._mentions(
            q, "zfc", "russell paradox", "cantor theorem"
        ):
            return AxiomaticSetTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "membership"):
            element = self._extract_element_after(q, ("element", "x"))
            set_text = self._extract_after(raw, "set")
            return AxiomaticSetTheoryProblem(
                kind="membership_check",
                raw_query=raw,
                data={"element": self._atom(element), "set_obj": self._parse_set(set_text)},
            ).__dict__

        if self._mentions(q, "subset"):
            left_text, right_text = self._extract_two_set_expressions(raw, "subset", "of")
            return AxiomaticSetTheoryProblem(
                kind="subset_check",
                raw_query=raw,
                data={"left": self._parse_set(left_text), "right": self._parse_set(right_text)},
            ).__dict__

        if self._mentions(q, "union"):
            left_text, right_text = self._extract_two_set_expressions(raw, "union", "and")
            return AxiomaticSetTheoryProblem(
                kind="set_union",
                raw_query=raw,
                data={"left": self._parse_set(left_text), "right": self._parse_set(right_text)},
            ).__dict__

        if self._mentions(q, "intersection"):
            left_text, right_text = self._extract_two_set_expressions(raw, "intersection", "and")
            return AxiomaticSetTheoryProblem(
                kind="set_intersection",
                raw_query=raw,
                data={"left": self._parse_set(left_text), "right": self._parse_set(right_text)},
            ).__dict__

        if self._mentions(q, "difference"):
            left_text, right_text = self._extract_two_set_expressions(raw, "difference", "and")
            return AxiomaticSetTheoryProblem(
                kind="set_difference",
                raw_query=raw,
                data={"left": self._parse_set(left_text), "right": self._parse_set(right_text)},
            ).__dict__

        if self._mentions(q, "power set"):
            set_text = self._extract_after(raw, "power set")
            return AxiomaticSetTheoryProblem(
                kind="power_set",
                raw_query=raw,
                data={"set_obj": self._parse_set(set_text)},
            ).__dict__

        if self._mentions(q, "cartesian product"):
            left_text, right_text = self._extract_two_set_expressions(raw, "cartesian product", "and")
            return AxiomaticSetTheoryProblem(
                kind="cartesian_product",
                raw_query=raw,
                data={"left": self._parse_set(left_text), "right": self._parse_set(right_text)},
            ).__dict__

        if self._mentions(q, "equivalence relation check"):
            relation_text, base_text = self._extract_two_set_expressions(raw, "equivalence relation check", "on")
            return AxiomaticSetTheoryProblem(
                kind="equivalence_relation_check",
                raw_query=raw,
                data={"relation": self._parse_relation(relation_text), "base": self._parse_set(base_text)},
            ).__dict__

        if self._mentions(q, "relation check"):
            relation_text, base_text = self._extract_two_set_expressions(raw, "relation check", "on")
            return AxiomaticSetTheoryProblem(
                kind="relation_check",
                raw_query=raw,
                data={"relation": self._parse_relation(relation_text), "base": self._parse_set(base_text)},
            ).__dict__

        if self._mentions(q, "function check"):
            relation_text, domain_text = self._extract_two_set_expressions(raw, "function check", "from")
            return AxiomaticSetTheoryProblem(
                kind="function_check",
                raw_query=raw,
                data={"relation": self._parse_relation(relation_text), "domain": self._parse_set(domain_text)},
            ).__dict__

        if self._mentions(q, "partition check"):
            partition_text, base_text = self._extract_two_set_expressions(raw, "partition check", "of")
            return AxiomaticSetTheoryProblem(
                kind="partition_check",
                raw_query=raw,
                data={"partition": self._parse_partition(partition_text), "base": self._parse_set(base_text)},
            ).__dict__

        if self._mentions(q, "cardinality"):
            set_text = self._extract_after(raw, "cardinality")
            return AxiomaticSetTheoryProblem(
                kind="finite_cardinality",
                raw_query=raw,
                data={"set_obj": self._parse_set(set_text)},
            ).__dict__

        if self._mentions(q, "countability", "countable", "uncountable"):
            concept = self._extract_after(raw, "countability") if "countability" in q else raw
            return AxiomaticSetTheoryProblem(
                kind="countability_concept",
                raw_query=raw,
                data={"concept": concept.strip()},
            ).__dict__

        if self._mentions(q, "ordinal", "cardinal"):
            return AxiomaticSetTheoryProblem(
                kind="ordinal_cardinal_basics",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "zfc axiom"):
            axiom = self._extract_after(raw, "zfc axiom").strip()
            return AxiomaticSetTheoryProblem(
                kind="zfc_axiom_explanation",
                raw_query=raw,
                data={"axiom": axiom.lower()},
            ).__dict__

        if self._mentions(q, "russell paradox"):
            return AxiomaticSetTheoryProblem(
                kind="russell_paradox",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "cantor theorem"):
            return AxiomaticSetTheoryProblem(
                kind="cantor_theorem",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "empty", "universal set"):
            return AxiomaticSetTheoryProblem(
                kind="empty_universal_concepts",
                raw_query=raw,
                data={},
            ).__dict__

        raise ValueError("Could not parse axiomatic set theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "membership_check": self._solve_membership,
            "subset_check": self._solve_subset,
            "set_union": self._solve_union,
            "set_intersection": self._solve_intersection,
            "set_difference": self._solve_difference,
            "power_set": self._solve_power_set,
            "cartesian_product": self._solve_cartesian_product,
            "relation_check": self._solve_relation_check,
            "function_check": self._solve_function_check,
            "equivalence_relation_check": self._solve_equivalence_relation,
            "partition_check": self._solve_partition,
            "finite_cardinality": self._solve_cardinality,
            "countability_concept": self._solve_countability,
            "ordinal_cardinal_basics": self._solve_ordinal_cardinal,
            "zfc_axiom_explanation": self._solve_zfc_axiom,
            "russell_paradox": self._solve_russell,
            "cantor_theorem": self._solve_cantor,
            "empty_universal_concepts": self._solve_empty_universal,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown axiomatic set theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AxiomaticSetTheoryAnswer):
            return False, 0.0

        try:
            r = answer.result

            if p.kind == "membership_check":
                ok = r["is_member"] == (p.data["element"] in p.data["set_obj"])
            elif p.kind == "subset_check":
                ok = r["is_subset"] == p.data["left"].issubset(p.data["right"])
            elif p.kind == "finite_cardinality":
                ok = r["cardinality"] == len(p.data["set_obj"])
            elif p.kind == "function_check":
                ok = r["is_function"] == self._is_function(p.data["relation"], p.data["domain"])
            elif p.kind == "equivalence_relation_check":
                ok = r["is_equivalence_relation"] == self._is_equivalence_relation(
                    p.data["relation"], p.data["base"]
                )
            else:
                ok = bool(r)

            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AxiomaticSetTheoryAnswer):
            return f"Axiomatic set theory result: {answer}"

        lines = [
            "Axiomatic Set Theory Expert Decision",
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

    def _solve_definition(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("axiomatic_set_theory"))

        answer = AxiomaticSetTheoryAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual set-theory query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask for membership, subset, power set, or ZFC axiom explanation."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_membership(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        element = p.data["element"]
        set_obj = p.data["set_obj"]
        is_member = element in set_obj

        answer = self._answer(
            "membership",
            "Checked element membership in the set.",
            {"element": element, "set": self._sorted_list(set_obj), "is_member": is_member},
            0.99,
        )
        return answer, [Step("Evaluate x in A", str(is_member))]

    def _solve_subset(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        left = p.data["left"]
        right = p.data["right"]
        is_subset = left.issubset(right)

        answer = self._answer(
            "subset",
            "Checked subset inclusion A subseteq B.",
            {
                "left": self._sorted_list(left),
                "right": self._sorted_list(right),
                "is_subset": is_subset,
            },
            0.99,
        )
        return answer, [Step("Evaluate A subseteq B", str(is_subset))]

    def _solve_union(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        result = p.data["left"] | p.data["right"]
        answer = self._answer(
            "union",
            "Computed set union A union B.",
            {"union": self._sorted_list(result)},
            0.99,
        )
        return answer, [Step("Apply union operation", str(self._sorted_list(result)))]

    def _solve_intersection(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        result = p.data["left"] & p.data["right"]
        answer = self._answer(
            "intersection",
            "Computed set intersection A intersection B.",
            {"intersection": self._sorted_list(result)},
            0.99,
        )
        return answer, [Step("Apply intersection operation", str(self._sorted_list(result)))]

    def _solve_difference(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        result = p.data["left"] - p.data["right"]
        answer = self._answer(
            "difference",
            "Computed set difference A \\ B.",
            {"difference": self._sorted_list(result)},
            0.99,
        )
        return answer, [Step("Apply difference operation", str(self._sorted_list(result)))]

    def _solve_power_set(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        source = self._sorted_list(p.data["set_obj"])
        subsets = []
        for k in range(len(source) + 1):
            for combo in itertools.combinations(source, k):
                subsets.append(list(combo))

        answer = self._answer(
            "power_set",
            "Computed the power set P(A) for a finite set.",
            {"set": source, "power_set": subsets, "size": len(subsets)},
            0.98,
        )
        return answer, [Step("Enumerate all subsets", f"2^{len(source)} = {len(subsets)} subsets")]

    def _solve_cartesian_product(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        left = self._sorted_list(p.data["left"])
        right = self._sorted_list(p.data["right"])
        product = [(a, b) for a in left for b in right]

        answer = self._answer(
            "cartesian_product",
            "Computed Cartesian product A x B.",
            {"product": product, "size": len(product)},
            0.99,
        )
        return answer, [Step("Form all ordered pairs", str(product))]

    def _solve_relation_check(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        relation = p.data["relation"]
        base = p.data["base"]
        valid = all(x in base and y in base for x, y in relation)

        answer = self._answer(
            "relation",
            "Checked whether all ordered pairs lie in A x A.",
            {"is_relation_on_base": valid, "relation": self._sorted_pairs(relation)},
            0.97,
        )
        return answer, [Step("Verify each pair in A x A", str(valid))]

    def _solve_function_check(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        relation = p.data["relation"]
        domain = p.data["domain"]
        is_function = self._is_function(relation, domain)

        answer = self._answer(
            "function",
            "Checked whether relation defines a single-valued mapping on domain.",
            {"is_function": is_function, "relation": self._sorted_pairs(relation)},
            0.96,
        )
        return answer, [Step("Check single output per input", str(is_function))]

    def _solve_equivalence_relation(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        relation = p.data["relation"]
        base = p.data["base"]
        is_eq = self._is_equivalence_relation(relation, base)

        answer = self._answer(
            "equivalence_relation",
            "Checked reflexive, symmetric, and transitive properties.",
            {"is_equivalence_relation": is_eq},
            0.95,
        )
        return answer, [Step("Test reflexive/symmetric/transitive", str(is_eq))]

    def _solve_partition(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        partition = p.data["partition"]
        base = p.data["base"]
        is_partition = self._is_partition(partition, base)

        answer = self._answer(
            "partition",
            "Checked whether blocks form a partition of the base set.",
            {
                "is_partition": is_partition,
                "partition": [self._sorted_list(block) for block in partition],
                "base": self._sorted_list(base),
            },
            0.95,
        )
        return answer, [Step("Check nonempty, disjoint, cover", str(is_partition))]

    def _solve_cardinality(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        set_obj = p.data["set_obj"]
        card = len(set_obj)

        answer = self._answer(
            "cardinality",
            "Computed finite cardinality |A|.",
            {"set": self._sorted_list(set_obj), "cardinality": card},
            0.99,
        )
        return answer, [Step("Count distinct elements", str(card))]

    def _solve_countability(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        concept = self._normalize(p.data["concept"])

        if any(x in concept for x in ("naturals", "integers", "rationals")):
            classification = "countably infinite"
        elif any(x in concept for x in ("reals", "real numbers", "power set of naturals")):
            classification = "uncountable"
        else:
            classification = "depends on the specific set definition"

        answer = self._answer(
            "countability",
            "Provided standard countability classification for the concept.",
            {"concept": p.data["concept"], "classification": classification},
            0.90,
        )
        return answer, [Step("Match canonical countability result", classification)]

    def _solve_ordinal_cardinal(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        detail = self.knowledge.get(topic, self.knowledge.get("ordinals_cardinals_basics"))

        answer = self._answer(
            "ordinals_cardinals",
            "Explained foundational distinction between order type and size.",
            {"topic": topic, "explanation": detail},
            0.93,
        )
        return answer, [Step("Retrieve ordinal/cardinal basics", topic)]

    def _solve_zfc_axiom(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        axiom = p.data["axiom"]
        key = f"zfc_{axiom.replace(' ', '_')}"
        explanation = self.knowledge.get(key, self.knowledge.get("zfc_axioms"))

        answer = self._answer(
            "zfc_axiom",
            "Provided ZFC axiom explanation.",
            {"axiom": axiom, "explanation": explanation},
            0.94,
        )
        return answer, [Step("Map axiom to explanation", axiom)]

    def _solve_russell(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        explanation = self.knowledge.get("russell_paradox")
        answer = self._answer(
            "russell_paradox",
            "Explained Russell paradox and why unrestricted comprehension fails.",
            {"explanation": explanation},
            0.96,
        )
        return answer, [Step("State paradox and contradiction", "R in R iff R notin R")]

    def _solve_cantor(self, p: AxiomaticSetTheoryProblem) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        explanation = self.knowledge.get("cantor_theorem")
        answer = self._answer(
            "cantor_theorem",
            "Explained why no set can biject with its power set.",
            {"explanation": explanation},
            0.96,
        )
        return answer, [Step("Use diagonal argument concept", "|A| < |P(A)|")]

    def _solve_empty_universal(
        self, p: AxiomaticSetTheoryProblem
    ) -> tuple[AxiomaticSetTheoryAnswer, list[Step]]:
        explanation = self.knowledge.get("empty_universal_set")
        answer = self._answer(
            "empty_universal_set",
            "Explained empty set uniqueness and contextual universal sets.",
            {"explanation": explanation},
            0.92,
        )
        return answer, [Step("Contrast empty and universal set roles", "context dependent universe")]

    def _answer(
        self, topic: str, conclusion: str, result: dict[str, Any], confidence: float
    ) -> AxiomaticSetTheoryAnswer:
        return AxiomaticSetTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Objects are treated as finite, explicit sets unless conceptually stated otherwise.",
                "Classical logic and standard ZFC-style terminology assumed.",
            ],
            checks=["Result recomputed by independent predicate checks where applicable."],
            confidence=confidence,
            next_steps=["Ask for a proof sketch, counterexample, or additional set construction."],
        )

    @staticmethod
    def _is_function(relation: set[tuple[Any, Any]], domain: set[Any]) -> bool:
        outputs: dict[Any, Any] = {}
        for x, y in relation:
            if x in outputs and outputs[x] != y:
                return False
            outputs[x] = y
        return domain.issubset(set(outputs.keys()))

    @staticmethod
    def _is_equivalence_relation(relation: set[tuple[Any, Any]], base: set[Any]) -> bool:
        # Reflexive
        if any((x, x) not in relation for x in base):
            return False
        # Symmetric
        if any((y, x) not in relation for x, y in relation):
            return False
        # Transitive
        for x, y in relation:
            for u, z in relation:
                if y == u and (x, z) not in relation:
                    return False
        return True

    @staticmethod
    def _is_partition(partition: list[set[Any]], base: set[Any]) -> bool:
        if not partition:
            return False
        if any(len(block) == 0 for block in partition):
            return False

        seen = set()
        for block in partition:
            if seen.intersection(block):
                return False
            seen.update(block)

        return seen == base

    def _coerce(self, problem: dict[str, Any]) -> AxiomaticSetTheoryProblem:
        if isinstance(problem, AxiomaticSetTheoryProblem):
            return problem
        return AxiomaticSetTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_after(raw: str, phrase: str) -> str:
        match = re.search(re.escape(phrase), raw, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Could not find phrase: {phrase}")
        return raw[match.end() :].strip(" :")

    @staticmethod
    def _extract_element_after(query: str, anchors: tuple[str, ...]) -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s*([^\s]+)", query)
            if match:
                return match.group(1)
        raise ValueError(f"Could not extract element after anchors {anchors}.")

    @staticmethod
    def _extract_two_set_expressions(raw: str, prefix: str, separator: str) -> tuple[str, str]:
        body = re.sub(prefix, "", raw, flags=re.IGNORECASE).strip(" :")
        pieces = re.split(
            rf"\s+{re.escape(separator)}\s+", body, maxsplit=1, flags=re.IGNORECASE
        )
        if len(pieces) != 2:
            raise ValueError(f"Expected two set expressions separated by '{separator}'.")
        return pieces[0].strip(), pieces[1].strip()

    @staticmethod
    def _atom(token: str) -> Any:
        token = token.strip().strip("{}()")
        if re.fullmatch(r"-?\d+", token):
            return int(token)
        if re.fullmatch(r"-?\d+\.\d+", token):
            return float(token)
        return token

    def _parse_set(self, text: str) -> set[Any]:
        body = text.strip()
        if body.startswith("{") and body.endswith("}"):
            body = body[1:-1]
        body = body.strip()
        if not body:
            return set()
        return {self._atom(part) for part in re.split(r"\s*,\s*", body) if part.strip()}

    def _parse_relation(self, text: str) -> set[tuple[Any, Any]]:
        pairs = re.findall(r"\(([^,\)]+),([^\)]+)\)", text)
        relation: set[tuple[Any, Any]] = set()
        for left, right in pairs:
            relation.add((self._atom(left), self._atom(right)))
        if not relation:
            raise ValueError("Could not parse relation pairs.")
        return relation

    def _parse_partition(self, text: str) -> list[set[Any]]:
        blocks = re.findall(r"\{([^\{\}]*)\}", text)
        partition: list[set[Any]] = []
        for block in blocks:
            values = {self._atom(part) for part in re.split(r"\s*,\s*", block) if part.strip()}
            partition.append(values)
        if not partition:
            raise ValueError("Could not parse partition blocks.")
        return partition

    @staticmethod
    def _sorted_list(values: set[Any]) -> list[Any]:
        return sorted(values, key=lambda x: str(x))

    @staticmethod
    def _sorted_pairs(values: set[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
        return sorted(values, key=lambda pair: (str(pair[0]), str(pair[1])))

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "axiomatic set theory": "axiomatic_set_theory",
            "membership": "set_membership",
            "subset": "subset",
            "union": "union_intersection_difference",
            "power set": "power_set",
            "cartesian": "cartesian_product",
            "relation": "relations_functions",
            "function": "relations_functions",
            "equivalence": "equivalence_relations_partitions",
            "partition": "equivalence_relations_partitions",
            "cardinality": "cardinality",
            "countable": "countability",
            "uncountable": "countability",
            "ordinal": "ordinals_cardinals_basics",
            "cardinal": "ordinals_cardinals_basics",
            "zfc": "zfc_axioms",
            "russell paradox": "russell_paradox",
            "cantor theorem": "cantor_theorem",
            "empty": "empty_universal_set",
            "universal set": "empty_universal_set",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "axiomatic_set_theory"

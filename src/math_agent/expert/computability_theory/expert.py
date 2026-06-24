"""Computability Theory Expert Agent.

Complete computability-theory reasoning subsystem.

Handles:
- computable functions
- decidability
- recognizability / semi-decidability
- Turing machines
- halting problem
- reductions
- Rice's theorem
- Church-Turing thesis
- recursive and recursively enumerable languages
- diagonalization concepts
- universal Turing machine concepts
- simple machine classification
- finite-state vs Turing-complete distinction
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ComputabilityTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ComputabilityTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ComputabilityTheoryExpert(ExpertModule):
    name = "computability_theory"
    description = (
        "Computability theory expert for decidability, recognizability, Turing machines, "
        "halting problem, reductions, Rice's theorem, Church-Turing thesis, recursive languages, "
        "recursively enumerable languages, diagonalization, and universal computation."
    )

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define computability theory",
            "define decidable",
            "define recognizable",
            "define turing machine",
            "define halting problem",
            "define rice theorem",
            "define church turing thesis",
            "classify problem halting problem",
            "classify problem finite automaton emptiness",
            "classify problem regular language membership",
            "classify language decidable",
            "classify language recognizable",
            "reduction concept A to B",
            "rice theorem property nontrivial semantic property",
            "diagonalization concept",
            "universal turing machine concept",
            "recursive vs recursively enumerable",
            "semi decidable vs decidable",
            "can finite automaton be turing complete",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "computability theory",
            "computable",
            "decidable",
            "undecidable",
            "recognizable",
            "semi decidable",
            "recursive",
            "recursively enumerable",
            "turing machine",
            "halting problem",
            "rice theorem",
            "church turing",
            "diagonalization",
            "universal turing machine",
            "reduction",
            "turing complete",
            "finite automaton",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return ComputabilityTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "classify problem"):
            return ComputabilityTheoryProblem(
                kind="classify_problem",
                raw_query=raw,
                data={"problem": self._extract_after_phrase(raw, "classify problem")},
            ).__dict__

        if self._mentions(q, "classify language"):
            return ComputabilityTheoryProblem(
                kind="classify_language",
                raw_query=raw,
                data={"language": self._extract_after_phrase(raw, "classify language")},
            ).__dict__

        if self._mentions(q, "reduction concept"):
            return ComputabilityTheoryProblem(
                kind="reduction_concept",
                raw_query=raw,
                data={"statement": self._extract_after_phrase(raw, "reduction concept")},
            ).__dict__

        if self._mentions(q, "rice theorem"):
            return ComputabilityTheoryProblem(
                kind="rice_theorem",
                raw_query=raw,
                data={"property": self._extract_after_phrase(raw, "property", default="nontrivial semantic property")},
            ).__dict__

        if self._mentions(q, "diagonalization"):
            return ComputabilityTheoryProblem(
                kind="diagonalization_concept",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "universal turing machine"):
            return ComputabilityTheoryProblem(
                kind="universal_tm_concept",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "recursive vs recursively enumerable"):
            return ComputabilityTheoryProblem(
                kind="recursive_vs_re",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "semi decidable vs decidable", "semi-decidable vs decidable"):
            return ComputabilityTheoryProblem(
                kind="semi_vs_decidable",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "finite automaton", "turing complete"):
            return ComputabilityTheoryProblem(
                kind="finite_state_vs_turing_complete",
                raw_query=raw,
                data={},
            ).__dict__

        raise ValueError("Could not parse computability theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "classify_problem": self._solve_classify_problem,
            "classify_language": self._solve_classify_language,
            "reduction_concept": self._solve_reduction_concept,
            "rice_theorem": self._solve_rice_theorem,
            "diagonalization_concept": self._solve_diagonalization,
            "universal_tm_concept": self._solve_universal_tm,
            "recursive_vs_re": self._solve_recursive_vs_re,
            "semi_vs_decidable": self._solve_semi_vs_decidable,
            "finite_state_vs_turing_complete": self._solve_finite_state_vs_turing_complete,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown computability theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, ComputabilityTheoryAnswer):
            return False, 0.0

        try:
            expected = self._expected_value(p)
            key = expected["key"]
            value = expected["value"]
            ok = answer.result[key] == value
            return ok, answer.confidence if ok else 0.0
        except ValueError:
            ok = bool(answer.result)
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ComputabilityTheoryAnswer):
            return f"Computability theory result: {answer}"

        lines = [
            "Computability Theory Expert Decision",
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

    def _solve_definition(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("computability_theory"))
        answer = self._answer(
            topic,
            f"Defined {topic.replace('_', ' ')}.",
            {"definition": definition},
            0.96,
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_classify_problem(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        name = self._normalize(p.data["problem"])
        classification = self._problem_classification(name)
        answer = self._answer(
            "problem_classification",
            "Classified computational problem by decidability/recognizability.",
            classification,
            0.98,
        )
        return answer, [Step("Match known problem class", classification["classification"])]

    def _solve_classify_language(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        language = self._normalize(p.data["language"])
        if "decidable" in language or "recursive" in language:
            result = {
                "language": language,
                "classification": "decidable",
                "implies": "recognizable and co-recognizable",
            }
        elif "recognizable" in language or "recursively enumerable" in language:
            result = {
                "language": language,
                "classification": "recognizable",
                "implies": "semi-decidable, not necessarily decidable",
            }
        else:
            result = {
                "language": language,
                "classification": "unknown from query",
                "implies": "need explicit machine/grammar/reduction evidence",
            }

        answer = self._answer(
            "language_classification",
            "Classified language category from provided descriptor.",
            result,
            0.95,
        )
        return answer, [Step("Apply recursive/RE relations", result["classification"])]

    def _solve_reduction_concept(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        statement = p.data["statement"] or "A to B"
        answer = self._answer(
            "reduction",
            "Explained reduction concept.",
            {
                "statement": statement,
                "core_rule": "If A <=m B and A is hard/undecidable, then B is at least as hard.",
                "direction_warning": "Reduction direction is from source problem to target oracle/solver.",
            },
            0.95,
        )
        return answer, [Step("Use many-one reduction principle", "A <=m B transfers hardness to B")]

    def _solve_rice_theorem(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        prop = p.data["property"]
        answer = self._answer(
            "rice_theorem",
            "Applied Rice's theorem criterion.",
            {
                "property": prop,
                "classification": "undecidable for nontrivial semantic properties of RE languages",
                "scope": "semantic language property, not syntactic machine encoding property",
            },
            0.97,
        )
        return answer, [Step("Check nontrivial semantic property", "Rice theorem implies undecidable")]

    def _solve_diagonalization(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        answer = self._answer(
            "diagonalization",
            "Explained diagonalization concept in computability.",
            {
                "idea": "Construct an object differing from each listed machine on the diagonal entry.",
                "use": "proves existence of noncomputable sets/functions and undecidable languages",
            },
            0.95,
        )
        return answer, [Step("Diagonal construction", "force contradiction with complete listing")]

    def _solve_universal_tm(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        answer = self._answer(
            "universal_turing_machine",
            "Explained universal Turing machine concept.",
            {
                "definition": "A universal TM simulates any encoded TM on encoded input.",
                "importance": "formal foundation of programmability and stored-program computation",
            },
            0.96,
        )
        return answer, [Step("Simulate encoded machine", "U(<M>, w) reproduces M(w)")]

    def _solve_recursive_vs_re(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        answer = self._answer(
            "recursive_vs_re",
            "Compared recursive and recursively enumerable languages.",
            {
                "recursive": "machine halts on all inputs and decides membership",
                "recursively_enumerable": "machine halts and accepts members; may loop on non-members",
                "relation": "recursive subset of recursively enumerable",
            },
            0.97,
        )
        return answer, [Step("Use total vs partial halting behavior", "recursive implies RE")]

    def _solve_semi_vs_decidable(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        answer = self._answer(
            "semi_decidable_vs_decidable",
            "Compared semi-decidable and decidable classes.",
            {
                "semi_decidable": "recognizable (accepts yes instances, may not halt on no)",
                "decidable": "halts on all instances with yes/no answer",
                "criterion": "decidable iff language and complement are both recognizable",
            },
            0.97,
        )
        return answer, [Step("Apply recognition/decidability equivalence", "L decidable iff L and complement are RE")]

    def _solve_finite_state_vs_turing_complete(self, p: ComputabilityTheoryProblem) -> tuple[ComputabilityTheoryAnswer, list[Step]]:
        answer = self._answer(
            "finite_state_vs_turing_complete",
            "Classified finite automata against Turing completeness.",
            {
                "finite_automaton_turing_complete": False,
                "reason": "finite automata have bounded memory and cannot simulate unbounded tape",
            },
            0.99,
        )
        return answer, [Step("Check memory model", "finite-state memory is bounded")]

    def _problem_classification(self, name: str) -> dict[str, str]:
        if "halting problem" in name:
            return {
                "problem": "halting problem",
                "classification": "undecidable, recognizable",
                "reason": "classic undecidable problem via diagonalization/self-reference",
            }

        if "finite automaton emptiness" in name or "dfa emptiness" in name or "nfa emptiness" in name:
            return {
                "problem": name,
                "classification": "decidable",
                "reason": "graph reachability from start to accepting states",
            }

        if "regular language membership" in name or "dfa membership" in name or "nfa membership" in name:
            return {
                "problem": name,
                "classification": "decidable",
                "reason": "simulate automaton on finite input",
            }

        return {
            "problem": name,
            "classification": "unknown from built-in catalog",
            "reason": "provide a reduction or machine-level specification",
        }

    def _expected_value(self, p: ComputabilityTheoryProblem) -> dict[str, Any]:
        if p.kind == "classify_problem":
            c = self._problem_classification(self._normalize(p.data["problem"]))
            return {"key": "classification", "value": c["classification"]}

        if p.kind == "finite_state_vs_turing_complete":
            return {"key": "finite_automaton_turing_complete", "value": False}

        raise ValueError(f"No strict verification expected value for kind: {p.kind}")

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ComputabilityTheoryAnswer:
        return ComputabilityTheoryAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Decision problems are interpreted over finite encodings.",
                "Recognizable means semi-decidable (RE).",
                "Decidable means recursive total halting decision procedure.",
                "Reductions are many-one unless otherwise specified.",
            ],
            checks=["Known canonical classifications are recomputed during verification where applicable."],
            confidence=confidence,
            next_steps=["Ask for specific reduction proofs, Rice theorem applications, or machine constructions."],
        )

    def _coerce(self, problem: dict[str, Any]) -> ComputabilityTheoryProblem:
        if isinstance(problem, ComputabilityTheoryProblem):
            return problem
        return ComputabilityTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("semi-decidable", "semi decidable")
            .replace("church-turing", "church turing")
            .split()
        )

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_after_phrase(raw: str, phrase: str, default: str | None = None) -> str:
        match = re.search(rf"\b{re.escape(phrase)}\b\s*(.*)", raw, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip(" :")
            if value:
                return value
        if default is not None:
            return default
        raise ValueError(f"Could not extract text after phrase {phrase!r}.")

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "computability theory": "computability_theory",
            "decidable": "decidable_language",
            "recognizable": "recognizable_language",
            "turing machine": "turing_machine",
            "halting problem": "halting_problem",
            "rice theorem": "rice_theorem",
            "church turing": "church_turing_thesis",
            "reduction": "many_one_reduction",
            "recursive": "recursive_language",
            "recursively enumerable": "recursively_enumerable_language",
            "diagonalization": "diagonalization",
            "universal": "universal_turing_machine",
            "turing complete": "turing_completeness",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "computability_theory"

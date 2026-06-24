"""Automata Theory Expert Agent.

Complete automata-theory reasoning subsystem.

Handles:
- finite automata concepts
- DFA simulation
- NFA concept explanation
- regular expressions
- regular languages
- transition tables
- accepted/rejected string checks
- language membership
- state reachability
- dead-state detection
- deterministic vs nondeterministic checks
- context-free grammar basics
- pushdown automata concepts
- Turing machine concepts
- Chomsky hierarchy
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class AutomataTheoryProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class AutomataTheoryAnswer:
    topic: str
    conclusion: str
    result: Any
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class AutomataTheoryExpert(ExpertModule):
    name = "automata_theory"
    description = (
        "Automata theory expert for DFA, NFA, regular languages, regular expressions, "
        "transition systems, grammar hierarchy, pushdown automata, and Turing machines."
    )

    DEFAULT_DFA_BINARY_ENDS_WITH_1 = {
        "states": ["q0", "q1"],
        "alphabet": ["0", "1"],
        "start": "q0",
        "accept": ["q1"],
        "transitions": {
            "q0": {"0": "q0", "1": "q1"},
            "q1": {"0": "q0", "1": "q1"},
        },
    }

    DEFAULT_DFA_EVEN_NUMBER_OF_1S = {
        "states": ["even", "odd"],
        "alphabet": ["0", "1"],
        "start": "even",
        "accept": ["even"],
        "transitions": {
            "even": {"0": "even", "1": "odd"},
            "odd": {"0": "odd", "1": "even"},
        },
    }

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define automata theory",
            "define dfa",
            "define nfa",
            "define regular language",
            "define pushdown automaton",
            "define turing machine",
            "chomsky hierarchy",
            "simulate dfa ends with 1 input 10101",
            "simulate dfa even ones input 1011",
            "regex binary ends with 1",
            "regex even number of zeros",
            "is deterministic transitions q0 0 q1 q0 1 q0 q1 0 q1 q1 1 q0",
            "reachable states start q0 transitions q0 0 q1 q1 1 q2 q3 0 q3",
            "dead states accept q2 transitions q0 0 q1 q1 1 q2 q3 0 q3",
            "grammar type rule S -> aSb",
            "language class a^n b^n",
            "language class a^n b^n c^n",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)

        terms = (
            "automata",
            "automata theory",
            "dfa",
            "nfa",
            "finite automaton",
            "finite automata",
            "regular language",
            "regular expression",
            "regex",
            "transition",
            "state machine",
            "deterministic",
            "nondeterministic",
            "pushdown automaton",
            "pda",
            "turing machine",
            "context free",
            "context-free",
            "grammar",
            "chomsky hierarchy",
            "reachable states",
            "dead states",
            "language class",
        )

        if any(term in q for term in terms):
            return 0.95

        return 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return AutomataTheoryProblem(
                kind="definition",
                raw_query=raw,
                data={"topic": self._detect_topic(q)},
            ).__dict__

        if self._mentions(q, "chomsky hierarchy"):
            return AutomataTheoryProblem(
                kind="chomsky_hierarchy",
                raw_query=raw,
                data={},
            ).__dict__

        if self._mentions(q, "simulate dfa ends with 1"):
            return AutomataTheoryProblem(
                kind="simulate_default_dfa",
                raw_query=raw,
                data={
                    "dfa_name": "binary_ends_with_1",
                    "dfa": self.DEFAULT_DFA_BINARY_ENDS_WITH_1,
                    "input": self._extract_string_after(q, ("input", "string")),
                },
            ).__dict__

        if self._mentions(q, "simulate dfa even ones", "simulate dfa even number of 1s"):
            return AutomataTheoryProblem(
                kind="simulate_default_dfa",
                raw_query=raw,
                data={
                    "dfa_name": "even_number_of_1s",
                    "dfa": self.DEFAULT_DFA_EVEN_NUMBER_OF_1S,
                    "input": self._extract_string_after(q, ("input", "string")),
                },
            ).__dict__

        if self._mentions(q, "regex binary ends with 1"):
            return AutomataTheoryProblem(
                kind="regex_known_language",
                raw_query=raw,
                data={"language": "binary_ends_with_1"},
            ).__dict__

        if self._mentions(q, "regex even number of zeros"):
            return AutomataTheoryProblem(
                kind="regex_known_language",
                raw_query=raw,
                data={"language": "even_number_of_zeros"},
            ).__dict__

        if self._mentions(q, "is deterministic"):
            transitions = self._parse_transition_pairs(q)
            return AutomataTheoryProblem(
                kind="determinism_check",
                raw_query=raw,
                data={"transitions": transitions},
            ).__dict__

        if self._mentions(q, "reachable states"):
            start = self._extract_symbol_after(q, ("start",), default="q0")
            transitions = self._parse_transition_pairs(q)
            return AutomataTheoryProblem(
                kind="reachable_states",
                raw_query=raw,
                data={"start": start, "transitions": transitions},
            ).__dict__

        if self._mentions(q, "dead states"):
            accept = self._extract_symbols_after(q, ("accept", "accepting"), default=[])
            transitions = self._parse_transition_pairs(q)
            return AutomataTheoryProblem(
                kind="dead_states",
                raw_query=raw,
                data={"accept": accept, "transitions": transitions},
            ).__dict__

        if self._mentions(q, "grammar type"):
            rule = self._extract_after(raw, "rule")
            return AutomataTheoryProblem(
                kind="grammar_rule_classification",
                raw_query=raw,
                data={"rule": rule},
            ).__dict__

        if self._mentions(q, "language class"):
            language = self._extract_after(raw, "language class")
            return AutomataTheoryProblem(
                kind="language_classification",
                raw_query=raw,
                data={"language": language},
            ).__dict__

        raise ValueError("Could not parse automata theory query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)

        handlers = {
            "definition": self._solve_definition,
            "chomsky_hierarchy": self._solve_chomsky_hierarchy,
            "simulate_default_dfa": self._solve_simulate_dfa,
            "regex_known_language": self._solve_regex_known_language,
            "determinism_check": self._solve_determinism_check,
            "reachable_states": self._solve_reachable_states,
            "dead_states": self._solve_dead_states,
            "grammar_rule_classification": self._solve_grammar_rule_classification,
            "language_classification": self._solve_language_classification,
        }

        if p.kind not in handlers:
            raise ValueError(f"Unknown automata theory kind: {p.kind}")

        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)

        if not isinstance(answer, AutomataTheoryAnswer):
            return False, 0.0

        try:
            r = answer.result

            if p.kind == "simulate_default_dfa":
                expected = self._simulate_dfa(p.data["dfa"], p.data["input"])
                ok = r["accepted"] == expected["accepted"] and r["final_state"] == expected["final_state"]

            elif p.kind == "determinism_check":
                expected = self._is_deterministic(p.data["transitions"])
                ok = r["is_deterministic"] == expected

            elif p.kind == "reachable_states":
                expected = self._reachable_states(p.data["start"], p.data["transitions"])
                ok = set(r["reachable_states"]) == expected

            elif p.kind == "dead_states":
                expected = self._dead_states(p.data["accept"], p.data["transitions"])
                ok = set(r["dead_states"]) == expected

            else:
                ok = bool(r)

            return ok, answer.confidence if ok else 0.0

        except Exception:
            return False, 0.0

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, AutomataTheoryAnswer):
            return f"Automata theory result: {answer}"

        lines = [
            "Automata Theory Expert Decision",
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

    def _solve_definition(self, p: AutomataTheoryProblem) -> tuple[AutomataTheoryAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge.get("automata_theory"))

        answer = AutomataTheoryAnswer(
            topic=topic,
            conclusion=f"Defined {topic.replace('_', ' ')}.",
            result={"definition": definition},
            assumptions=["Conceptual automata-theory query."],
            checks=["Definition retrieved from local knowledge base."],
            confidence=0.96,
            next_steps=["Ask to simulate a DFA, classify a language, or inspect a transition table."],
        )
        return answer, [Step("Retrieve definition", topic)]

    def _solve_chomsky_hierarchy(self, p: AutomataTheoryProblem) -> tuple[AutomataTheoryAnswer, list[Step]]:
        hierarchy = [
            {
                "type": "Type 3",
                "name": "Regular",
                "machine": "Finite automata",
                "grammar": "Regular grammar",
            },
            {
                "type": "Type 2",
                "name": "Context-free",
                "machine": "Pushdown automata",
                "grammar": "Context-free grammar",
            },
            {
                "type": "Type 1",
                "name": "Context-sensitive",
                "machine": "Linear bounded automata",
                "grammar": "Context-sensitive grammar",
            },
            {
                "type": "Type 0",
                "name": "Recursively enumerable",
                "machine": "Turing machine",
                "grammar": "Unrestricted grammar",
            },
        ]

        answer = AutomataTheoryAnswer(
            topic="chomsky_hierarchy",
            conclusion="Returned the Chomsky hierarchy of formal languages.",
            result={"hierarchy": hierarchy},
            assumptions=["Standard theoretical computer science hierarchy."],
            checks=["Listed Type 3 through Type 0 in increasing expressive power."],
            confidence=0.98,
            next_steps=["Ask for examples of each language class."],
        )
        return answer, [Step("List Chomsky hierarchy", str(hierarchy))]

    def _solve_simulate_dfa(self, p: AutomataTheoryProblem) -> tuple[AutomataTheoryAnswer, list[Step]]:
        dfa = p.data["dfa"]
        input_string = p.data["input"]
        simulation = self._simulate_dfa(dfa, input_string)

        answer = AutomataTheoryAnswer(
            topic="dfa_simulation",
            conclusion=f"Simulated DFA {p.data['dfa_name']} on input string.",
            result=simulation,
            assumptions=[
                "Input symbols must belong to the DFA alphabet.",
                "DFA transition function is total for used symbols.",
            ],
            checks=["Final state is accepting iff it belongs to accept set."],
            confidence=0.99,
            next_steps=["Ask for transition trace or minimization."],
        )
        return answer, [Step("Run DFA transition function", str(simulation["trace"]))]

    def _solve_regex_known_language(self, p: AutomataTheoryProblem) -> tuple[AutomataTheoryAnswer, list[Step]]:
        language = p.data["language"]

        regex_map = {
            "binary_ends_with_1": "(0|1)*1",
            "even_number_of_zeros": "1*(01*01*)*",
        }

        descriptions = {
            "binary_ends_with_1": "All binary strings ending in 1.",
            "even_number_of_zeros": "All binary strings with an even number of 0 symbols.",
        }

        regex = regex_map[language]

        answer = AutomataTheoryAnswer(
            topic="regular_expression",
            conclusion="Returned a regular expression for the known regular language.",
            result={"language": language, "description": descriptions[language], "regex": regex},
            assumptions=["Alphabet is {0,1}."],
            checks=["Regex matches the stated known regular-language pattern."],
            confidence=0.96,
            next_steps=["Ask to build equivalent DFA or NFA."],
        )
        return answer, [Step("Select known regex", regex)]

    def _solve_determinism_check(self, p: AutomataTheoryProblem) -> tuple[AutomataTheoryAnswer, list[Step]]:
        transitions = p.data["transitions"]
        deterministic = self._is_deterministic(transitions)

        answer = AutomataTheoryAnswer(
            topic="determinism",
            conclusion="Checked whether transition relation is deterministic.",
            result={"is_deterministic": deterministic, "transition_count": len(transitions)},
            assumptions=["Transitions are triples: source, symbol, destination."],
            checks=["A DFA cannot have two destinations for the same source and symbol."],
            confidence=0.97,
            next_steps=["Ask for NFA-to-DFA subset construction."],
        )
        return answer, [Step("Check duplicate state-symbol pairs", str(deterministic))]

    def _solve_reachable_states(self, p: AutomataTheoryProblem) -> tuple[AutomataTheoryAnswer, list[Step]]:
        start = p.data["start"]
        transitions = p.data["transitions"]
        reachable = sorted(self._reachable_states(start, transitions))

        answer = AutomataTheoryAnswer(
            topic="reachability",
            conclusion="Computed states reachable from the start state.",
            result={"start": start, "reachable_states": reachable},
            assumptions=["Transitions are directed.", "Input symbols are ignored for graph reachability."],
            checks=["Reachability computed by graph traversal."],
            confidence=0.98,
            next_steps=["Ask for unreachable-state removal."],
        )
        return answer, [Step("Traverse transition graph", str(reachable))]

    def _solve_dead_states(self, p: AutomataTheoryProblem) -> tuple[AutomataTheoryAnswer, list[Step]]:
        accept = p.data["accept"]
        transitions = p.data["transitions"]
        dead = sorted(self._dead_states(accept, transitions))

        answer = AutomataTheoryAnswer(
            topic="dead_states",
            conclusion="Computed states that cannot reach an accepting state.",
            result={"accepting_states": accept, "dead_states": dead},
            assumptions=["Transitions are directed.", "A dead state cannot reach any accepting state."],
            checks=["Reverse reachability from accepting states computed."],
            confidence=0.97,
            next_steps=["Ask for DFA cleanup or minimization."],
        )
        return answer, [Step("Find states not reaching accept set", str(dead))]

    def _solve_grammar_rule_classification(
        self, p: AutomataTheoryProblem
    ) -> tuple[AutomataTheoryAnswer, list[Step]]:
        rule = p.data["rule"]
        classification = self._classify_grammar_rule(rule)

        answer = AutomataTheoryAnswer(
            topic="grammar_classification",
            conclusion="Classified grammar rule by structural form.",
            result={"rule": rule, "classification": classification},
            assumptions=["Single production rule only; full grammar may require more global checks."],
            checks=["Rule form inspected for regular/context-free/context-sensitive pattern."],
            confidence=0.88,
            next_steps=["Provide full grammar for stronger classification."],
        )
        return answer, [Step("Inspect production rule", classification)]

    def _solve_language_classification(
        self, p: AutomataTheoryProblem
    ) -> tuple[AutomataTheoryAnswer, list[Step]]:
        language = p.data["language"].strip()
        classification = self._classify_language(language)

        answer = AutomataTheoryAnswer(
            topic="language_classification",
            conclusion="Classified common formal-language pattern.",
            result={"language": language, "classification": classification},
            assumptions=["Pattern is interpreted informally from standard examples."],
            checks=["Matched against known canonical language classes."],
            confidence=0.86,
            next_steps=["Ask for proof using pumping lemma or automaton construction."],
        )
        return answer, [Step("Match known language family", classification)]

    def _simulate_dfa(self, dfa: dict[str, Any], input_string: str) -> dict[str, Any]:
        state = dfa["start"]
        trace = [state]

        for symbol in input_string:
            if symbol not in dfa["alphabet"]:
                raise ValueError(f"Input symbol {symbol!r} is not in alphabet.")
            state = dfa["transitions"][state][symbol]
            trace.append(state)

        accepted = state in set(dfa["accept"])

        return {
            "input": input_string,
            "trace": trace,
            "final_state": state,
            "accepted": accepted,
        }

    @staticmethod
    def _is_deterministic(transitions: list[tuple[str, str, str]]) -> bool:
        seen = {}
        for source, symbol, destination in transitions:
            key = (source, symbol)
            if key in seen and seen[key] != destination:
                return False
            seen[key] = destination
        return True

    @staticmethod
    def _reachable_states(start: str, transitions: list[tuple[str, str, str]]) -> set[str]:
        graph: dict[str, list[str]] = {}
        for source, _symbol, destination in transitions:
            graph.setdefault(source, []).append(destination)
            graph.setdefault(destination, [])

        reachable = set()
        stack = [start]

        while stack:
            state = stack.pop()
            if state in reachable:
                continue
            reachable.add(state)
            stack.extend(graph.get(state, []))

        return reachable

    @staticmethod
    def _dead_states(accept: list[str], transitions: list[tuple[str, str, str]]) -> set[str]:
        states = set()
        reverse_graph: dict[str, list[str]] = {}

        for source, _symbol, destination in transitions:
            states.add(source)
            states.add(destination)
            reverse_graph.setdefault(destination, []).append(source)
            reverse_graph.setdefault(source, [])

        can_reach_accept = set()
        stack = list(accept)

        while stack:
            state = stack.pop()
            if state in can_reach_accept:
                continue
            can_reach_accept.add(state)
            stack.extend(reverse_graph.get(state, []))

        return states - can_reach_accept

    @staticmethod
    def _classify_grammar_rule(rule: str) -> str:
        if "->" not in rule:
            return "invalid or unknown rule format"

        lhs, rhs = [part.strip() for part in rule.split("->", 1)]

        lhs_symbols = lhs.replace(" ", "")
        rhs_symbols = rhs.replace(" ", "")

        if len(lhs_symbols) == 1 and lhs_symbols.isupper():
            if re.fullmatch(r"[a-z]?[A-Z]?|[a-z]*|e", rhs_symbols):
                return "regular grammar rule candidate"
            return "context-free grammar rule"

        if len(rhs_symbols) >= len(lhs_symbols):
            return "context-sensitive grammar rule candidate"

        return "unrestricted grammar rule"

    @staticmethod
    def _classify_language(language: str) -> str:
        normalized = language.lower().replace(" ", "")

        if "a^nb^n" in normalized and "c^n" not in normalized:
            return "context-free but not regular"
        if "a^nb^nc^n" in normalized:
            return "context-sensitive, not context-free"
        if "(0|1)*" in normalized or "regular" in normalized:
            return "regular"
        if "palindrome" in normalized:
            return "context-free candidate"
        return "unknown; needs formal grammar or automaton proof"

    def _coerce(self, problem: dict[str, Any]) -> AutomataTheoryProblem:
        if isinstance(problem, AutomataTheoryProblem):
            return problem
        return AutomataTheoryProblem(
            kind=problem["kind"],
            raw_query=problem["raw_query"],
            data=problem.get("data", {}),
        )

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().strip().replace("context-free", "context free").split())

    @staticmethod
    def _mentions(query: str, *phrases: str) -> bool:
        return any(phrase in query for phrase in phrases)

    @staticmethod
    def _extract_string_after(query: str, anchors: tuple[str, ...]) -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s*([01a-zA-Z]+)", query)
            if match:
                return match.group(1)
        raise ValueError(f"Could not extract input string after anchors {anchors}.")

    @staticmethod
    def _extract_symbol_after(query: str, anchors: tuple[str, ...], default: str | None = None) -> str:
        for anchor in sorted(anchors, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(anchor)}\b\s*([a-zA-Z]\w*)", query)
            if match:
                return match.group(1)
        if default is not None:
            return default
        raise ValueError(f"Could not extract symbol after anchors {anchors}.")

    @staticmethod
    def _extract_symbols_after(
        query: str, anchors: tuple[str, ...], default: list[str] | None = None
    ) -> list[str]:
        for anchor in sorted(anchors, key=len, reverse=True):
            start = re.search(rf"\b{re.escape(anchor)}\b", query)
            if not start:
                continue
            remainder = query[start.end() :]
            remainder = re.split(r"\btransitions\b", remainder, maxsplit=1)[0]
            symbols = re.findall(r"[a-zA-Z]\w*", remainder)
            if symbols:
                return symbols
        return default or []

    @staticmethod
    def _extract_after(raw: str, phrase: str) -> str:
        match = re.search(re.escape(phrase), raw, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Could not find phrase: {phrase}")
        return raw[match.end() :].strip(" :")

    @staticmethod
    def _parse_transition_pairs(query: str) -> list[tuple[str, str, str]]:
        """Parse triples like: q0 0 q1 q0 1 q0."""

        tokens = re.findall(r"q\d+|[a-zA-Z]+|\d", query)
        skip_words = {
            "is",
            "deterministic",
            "transitions",
            "reachable",
            "states",
            "start",
            "dead",
            "accept",
            "accepting",
        }
        clean = [token for token in tokens if token not in skip_words]

        triples: list[tuple[str, str, str]] = []
        i = 0

        while i + 2 < len(clean):
            source, symbol, destination = clean[i], clean[i + 1], clean[i + 2]
            if re.fullmatch(r"q\d+|[a-zA-Z]\w*", source) and re.fullmatch(r"[a-zA-Z0-9]", symbol):
                triples.append((source, symbol, destination))
                i += 3
            else:
                i += 1

        if not triples:
            raise ValueError("Could not parse transition triples.")

        return triples

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "automata theory": "automata_theory",
            "dfa": "dfa",
            "deterministic finite automaton": "dfa",
            "nfa": "nfa",
            "nondeterministic finite automaton": "nfa",
            "regular language": "regular_language",
            "regular expression": "regular_expression",
            "regex": "regular_expression",
            "pushdown automaton": "pushdown_automaton",
            "pda": "pushdown_automaton",
            "turing machine": "turing_machine",
            "context free": "context_free_grammar",
            "grammar": "formal_grammar",
            "chomsky hierarchy": "chomsky_hierarchy",
        }

        for key, value in mapping.items():
            if key in query:
                return value

        return "automata_theory"

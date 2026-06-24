"""Knowledge base for the Automata Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "automata_theory": (
        "Automata theory studies abstract machines and formal languages, including finite automata, "
        "regular languages, pushdown automata, context-free grammars, and Turing machines."
    ),
    "dfa": (
        "A deterministic finite automaton has a finite set of states, an input alphabet, one start state, "
        "accepting states, and exactly one transition for each state-symbol pair."
    ),
    "nfa": (
        "A nondeterministic finite automaton may have multiple possible transitions for the same state-symbol pair "
        "and may include epsilon transitions."
    ),
    "regular_language": (
        "A regular language is a language recognized by a finite automaton and describable by a regular expression."
    ),
    "regular_expression": (
        "A regular expression describes regular languages using union, concatenation, and Kleene star."
    ),
    "transition_function": (
        "A transition function describes how an automaton moves from one state to another after reading input."
    ),
    "state_machine": ("A state machine models computation as transitions between discrete states."),
    "pushdown_automaton": (
        "A pushdown automaton is a finite automaton with a stack and recognizes context-free languages."
    ),
    "context_free_grammar": (
        "A context-free grammar has production rules with a single nonterminal on the left-hand side."
    ),
    "formal_grammar": (
        "A formal grammar is a system of production rules for generating strings in a formal language."
    ),
    "turing_machine": (
        "A Turing machine is an abstract computational model with a tape, head, states, and transition rules."
    ),
    "chomsky_hierarchy": (
        "The Chomsky hierarchy classifies languages into regular, context-free, context-sensitive, "
        "and recursively enumerable classes."
    ),
    "reachability": ("Reachability asks which states can be visited from a start state through transitions."),
    "dead_states": ("A dead state cannot reach any accepting state."),
    "determinism": (
        "An automaton is deterministic if every state-symbol pair has at most one destination."
    ),
    "language_classification": (
        "Language classification identifies whether a language is regular, context-free, context-sensitive, "
        "or recursively enumerable."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["automata_theory", "dfa", "nfa", "regular_language"],
    "chomsky_hierarchy": ["chomsky_hierarchy", "formal_grammar"],
    "simulate_default_dfa": ["dfa", "transition_function", "regular_language"],
    "regex_known_language": ["regular_expression", "regular_language"],
    "determinism_check": ["determinism", "dfa", "nfa"],
    "reachable_states": ["reachability", "transition_function"],
    "dead_states": ["dead_states", "reachability"],
    "grammar_rule_classification": ["formal_grammar", "context_free_grammar", "chomsky_hierarchy"],
    "language_classification": ["language_classification", "chomsky_hierarchy"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "automata_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

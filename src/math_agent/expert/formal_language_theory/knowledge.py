"""Knowledge base for the Formal Language Theory expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "formal_language_theory": (
        "Formal language theory studies alphabets, words, grammars, and automata used to describe and recognize languages."
    ),
    "alphabet": "An alphabet is a finite nonempty set of symbols.",
    "word_membership": "A word belongs to Sigma* when every symbol in the word is in alphabet Sigma.",
    "language_size": "The number of words of exact length n over alphabet size k is k^n.",
    "kleene_star": "Words of length up to n over alphabet size k count as sum_{i=0}^n k^i.",
    "concatenation": "Concatenation of words of lengths m and n has length m+n.",
    "dfa": "A complete DFA with |Q| states and alphabet size |Sigma| has |Q|*|Sigma| transitions.",
    "nfa": "An NFA may branch, and transition relation size can scale up to O(|Q|^2|Sigma|).",
    "dfa_complement": "Complementing a complete DFA swaps accepting and non-accepting states.",
    "product_automaton": "Product constructions combine state spaces by Cartesian product.",
    "grammar": "A grammar is a tuple (N, Sigma, P, S) with production rules P.",
    "right_linear_grammar": "Right-linear grammar productions are of form A->wB, A->w, or epsilon (regular grammars).",
    "pumping_lemma": "For regular languages, pumping length can be taken as number of DFA states.",
    "regex_size": "Simple syntax-size bounds for regex composition add operand sizes plus operator overhead.",
    "homomorphism": "A homomorphism maps symbols to strings and extends by concatenation.",
    "palindrome": "A palindrome reads the same forward and backward.",
    "substring": "A substring is a contiguous block of symbols inside a word.",
    "cnf": "CNF conversion introduces helper nonterminals and binary/nonterminal-normalized productions.",
    "parse_tree": "A full binary parse tree with L leaves has L-1 internal nodes and 2L-1 total nodes.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["formal_language_theory"],
    "alphabet_size": ["alphabet"],
    "word_membership": ["word_membership", "alphabet"],
    "language_size_exact_length": ["language_size"],
    "language_size_upto_length": ["kleene_star"],
    "concatenation_length": ["concatenation"],
    "shortest_concatenation_length": ["concatenation"],
    "dfa_transition_count": ["dfa"],
    "nfa_max_transition_count": ["nfa"],
    "dfa_complement_accepting_count": ["dfa_complement", "dfa"],
    "dfa_product_state_count": ["product_automaton", "dfa"],
    "grammar_production_count": ["grammar"],
    "right_linear_grammar_check": ["right_linear_grammar", "grammar"],
    "pumping_lemma_threshold_regular": ["pumping_lemma", "dfa"],
    "regex_union_size_bound": ["regex_size"],
    "regex_concat_size_bound": ["regex_size"],
    "homomorphism_image_length": ["homomorphism"],
    "palindrome_membership": ["palindrome", "word_membership"],
    "substring_membership": ["substring"],
    "cnf_helper_bound": ["cnf"],
    "full_binary_parse_tree_nodes": ["parse_tree"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "formal_language_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

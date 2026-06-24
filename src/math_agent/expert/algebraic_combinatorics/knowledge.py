"""Knowledge base for the Algebraic Combinatorics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "algebraic_combinatorics": (
        "Algebraic combinatorics studies counting problems using algebraic structures, "
        "including generating functions, symmetric functions, partitions, tableaux, "
        "graphs, posets, group actions, and polynomial identities."
    ),
    "factorial": (
        "Factorial n! counts arrangements of n distinct objects and is defined as "
        "n! = n(n-1)...1 with 0! = 1."
    ),
    "permutations": "Permutations count ordered selections. P(n,r)=n!/(n-r)!.",
    "binomial_coefficient": "The binomial coefficient C(n,k) counts k-element subsets of an n-element set.",
    "pascal_identity": "Pascal's identity states C(n,k-1)+C(n,k)=C(n+1,k).",
    "vandermonde_identity": "Vandermonde's identity states sum C(r,k)C(s,n-k)=C(r+s,n).",
    "generating_functions": "A generating function encodes a sequence as coefficients of a formal power series.",
    "recurrence_relations": "A recurrence relation defines each term of a sequence using previous terms.",
    "integer_partitions": (
        "An integer partition writes n as a sum of positive integers where order does not matter."
    ),
    "integer_compositions": (
        "An integer composition writes n as a sum of positive integers where order matters."
    ),
    "young_tableaux": "Young tableaux are fillings of Young diagrams used in symmetric group representation theory.",
    "hook_length_formula": "The hook-length formula counts standard Young tableaux of a given partition shape.",
    "chromatic_polynomial": "The chromatic polynomial counts proper graph colorings as a function of the number of colors.",
    "cycle_index": "Cycle index polynomials encode group actions by cycle structure and support Polya enumeration.",
    "polya_enumeration": "Polya enumeration counts objects up to symmetry using group actions and cycle indices.",
    "q_binomial": (
        "q-binomial coefficients are q-analogues of binomial coefficients and count subspaces over finite fields."
    ),
}

RELATED: dict[str, list[str]] = {
    "factorial": ["factorial", "permutations"],
    "permutations": ["permutations", "factorial"],
    "binomial_coefficient": ["binomial_coefficient", "factorial"],
    "pascal_identity": ["pascal_identity", "binomial_coefficient"],
    "vandermonde_identity": ["vandermonde_identity", "binomial_coefficient", "generating_functions"],
    "integer_partitions": ["integer_partitions", "generating_functions"],
    "integer_compositions": ["integer_compositions", "generating_functions"],
    "geometric_generating_coefficient": ["generating_functions"],
    "fibonacci_recurrence": ["recurrence_relations", "generating_functions"],
    "chromatic_polynomial_complete_graph": ["chromatic_polynomial"],
    "cycle_index_symmetric_group_small": ["cycle_index", "polya_enumeration"],
    "standard_young_tableaux_hook_length": ["young_tableaux", "hook_length_formula"],
    "q_binomial_concept": ["q_binomial"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "algebraic_combinatorics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

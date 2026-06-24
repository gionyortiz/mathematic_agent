"""Knowledge base for the Axiomatic Set Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "axiomatic_set_theory": (
        "Axiomatic set theory formalizes mathematics through sets and axioms, "
        "typically in the ZFC framework."
    ),
    "set_membership": (
        "Membership x in A means x is an element of set A."
    ),
    "subset": (
        "A subseteq B means every element of A is also an element of B."
    ),
    "union_intersection_difference": (
        "Union combines elements, intersection keeps shared elements, and difference removes elements of one set from another."
    ),
    "power_set": (
        "The power set P(A) is the set of all subsets of A, and for finite A with |A|=n, |P(A)|=2^n."
    ),
    "cartesian_product": (
        "Cartesian product A x B is the set of ordered pairs (a,b) with a in A and b in B."
    ),
    "relations_functions": (
        "A relation is a subset of A x B. A function assigns each input exactly one output."
    ),
    "equivalence_relations_partitions": (
        "Equivalence relations are reflexive, symmetric, and transitive, and correspond to partitions of a set."
    ),
    "cardinality": (
        "Cardinality measures the size of a set; finite cardinality counts distinct elements."
    ),
    "countability": (
        "A set is countable if it is finite or bijective with the naturals; uncountable sets are not."
    ),
    "ordinals_cardinals_basics": (
        "Ordinals describe order types of well-ordered sets; cardinals describe size up to bijection."
    ),
    "zfc_axioms": (
        "ZFC includes Extensionality, Foundation, Pairing, Union, Power Set, Infinity, Separation, Replacement, and Choice."
    ),
    "zfc_pairing": (
        "Pairing axiom: for any a,b there exists a set {a,b}."
    ),
    "zfc_union": (
        "Union axiom: for any set A there exists the union set containing elements of elements of A."
    ),
    "zfc_power_set": (
        "Power set axiom: for any set A there exists P(A), the set of all subsets of A."
    ),
    "zfc_infinity": (
        "Infinity axiom ensures the existence of an infinite set."
    ),
    "zfc_choice": (
        "Choice axiom states that every family of nonempty sets has a choice function."
    ),
    "russell_paradox": (
        "Russell paradox shows unrestricted comprehension is inconsistent: R={x | x notin x} leads to R in R iff R notin R."
    ),
    "cantor_theorem": (
        "Cantor theorem states no function from A to its power set P(A) is surjective, so |A| < |P(A)|."
    ),
    "empty_universal_set": (
        "The empty set is unique and has no elements. A universal set is context-dependent and not part of unrestricted set formation in ZFC."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["axiomatic_set_theory"],
    "membership_check": ["set_membership"],
    "subset_check": ["subset"],
    "set_union": ["union_intersection_difference"],
    "set_intersection": ["union_intersection_difference"],
    "set_difference": ["union_intersection_difference"],
    "power_set": ["power_set"],
    "cartesian_product": ["cartesian_product"],
    "relation_check": ["relations_functions"],
    "function_check": ["relations_functions"],
    "equivalence_relation_check": ["equivalence_relations_partitions"],
    "partition_check": ["equivalence_relations_partitions"],
    "finite_cardinality": ["cardinality"],
    "countability_concept": ["countability"],
    "ordinal_cardinal_basics": ["ordinals_cardinals_basics"],
    "zfc_axiom_explanation": ["zfc_axioms"],
    "russell_paradox": ["russell_paradox"],
    "cantor_theorem": ["cantor_theorem"],
    "empty_universal_concepts": ["empty_universal_set"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "axiomatic_set_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

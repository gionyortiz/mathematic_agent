"""Knowledge base for the Discrete Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "discrete_mathematics": (
        "Discrete mathematics studies finite or countable structures such as sets, logic, relations, "
        "functions, integers, graphs, trees, recurrences, and counting systems."
    ),
    "set_theory": (
        "Set theory studies collections of objects and operations such as union, intersection, "
        "difference, and Cartesian product."
    ),
    "propositional_logic": (
        "Propositional logic studies truth values and logical connectives such as not, and, or, "
        "implication, and biconditional."
    ),
    "relations": (
        "A binary relation on a set is a set of ordered pairs. Key properties include reflexive, "
        "symmetric, antisymmetric, and transitive."
    ),
    "finite_functions": (
        "A finite function maps every domain element to exactly one codomain element."
    ),
    "permutations": (
        "A permutation counts ordered selections. nPr = n!/(n-r)!."
    ),
    "combinations": (
        "A combination counts unordered selections. nCr = n!/(r!(n-r)!)."
    ),
    "inclusion_exclusion": (
        "For two sets, |A or B| = |A| + |B| - |A and B|."
    ),
    "pigeonhole_principle": (
        "If items are placed into boxes, at least one box contains at least ceil(items/boxes) items."
    ),
    "modular_arithmetic": (
        "Modular arithmetic performs arithmetic on remainders modulo m."
    ),
    "gcd_lcm": (
        "The gcd is the greatest common divisor. The lcm is the least common multiple."
    ),
    "recurrences": (
        "A recurrence defines each term of a sequence from earlier terms."
    ),
    "graph_theory": (
        "Graph theory studies vertices and edges and structures such as paths, degrees, trees, "
        "and connectivity."
    ),
    "trees": (
        "A tree is a connected acyclic graph. A tree with n vertices has n-1 edges."
    ),
    "adjacency_matrix": (
        "An adjacency matrix records which pairs of vertices are connected by edges."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["discrete_mathematics", "set_theory", "graph_theory"],
    "set_union": ["set_theory"],
    "set_intersection": ["set_theory"],
    "set_difference": ["set_theory"],
    "cartesian_product": ["set_theory"],
    "power_set_size": ["set_theory"],
    "truth_not": ["propositional_logic"],
    "truth_and": ["propositional_logic"],
    "truth_or": ["propositional_logic"],
    "truth_implies": ["propositional_logic"],
    "truth_biconditional": ["propositional_logic"],
    "demorgan_law": ["propositional_logic"],
    "relation_properties": ["relations"],
    "function_check": ["finite_functions"],
    "permutation": ["permutations"],
    "combination": ["combinations"],
    "inclusion_exclusion_two": ["inclusion_exclusion"],
    "pigeonhole_minimum_box": ["pigeonhole_principle"],
    "mod_add": ["modular_arithmetic"],
    "mod_multiply": ["modular_arithmetic"],
    "gcd": ["gcd_lcm"],
    "lcm": ["gcd_lcm"],
    "recurrence_arithmetic": ["recurrences"],
    "recurrence_geometric": ["recurrences"],
    "graph_degree": ["graph_theory"],
    "tree_edges": ["trees"],
    "adjacency_matrix": ["adjacency_matrix", "graph_theory"],
    "path_length": ["graph_theory"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "discrete_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

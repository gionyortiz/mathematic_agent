"""Knowledge base for the Enumerative Combinatorics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "enumerative_combinatorics": (
        "Enumerative combinatorics studies exact counting of finite structures, including arrangements, "
        "selections, partitions, compositions, set partitions, paths, and counting sequences."
    ),
    "factorial": (
        "The factorial n! counts ways to arrange n distinct objects in a line."
    ),
    "permutations": (
        "Permutations count ordered selections. nPr = n!/(n-r)!."
    ),
    "combinations": (
        "Combinations count unordered selections. C(n,r)=n!/(r!(n-r)!)."
    ),
    "combinations_with_repetition": (
        "Combinations with repetition count multisets: C(n+r-1,r)."
    ),
    "circular_permutations": (
        "Circular permutations of n distinct objects up to rotation count (n-1)! arrangements."
    ),
    "multinomial_coefficients": (
        "The multinomial coefficient n!/(k1!k2!...km!) counts arrangements with repeated categories."
    ),
    "integer_compositions": (
        "A composition of n into k positive parts is an ordered sum; count C(n-1,k-1)."
    ),
    "weak_compositions": (
        "A weak composition of n into k nonnegative parts is counted by C(n+k-1,k-1)."
    ),
    "integer_partitions": (
        "A partition of n is an unordered sum of positive integers."
    ),
    "derangements": (
        "A derangement is a permutation with no fixed points, counted by !n."
    ),
    "inclusion_exclusion": (
        "Inclusion-exclusion counts unions by adding individual sizes, subtracting pairwise overlaps, and adding higher overlaps."
    ),
    "stirling_numbers": (
        "Stirling numbers of the second kind S(n,k) count ways to partition n labeled objects into k nonempty unlabeled blocks."
    ),
    "bell_numbers": (
        "Bell numbers count all partitions of an n-element set."
    ),
    "catalan_numbers": (
        "Catalan numbers count many recursive structures, including balanced parentheses and triangulations."
    ),
    "pascal_recurrence": (
        "Pascal's recurrence is C(n,k)=C(n-1,k)+C(n-1,k-1)."
    ),
    "binomial_coefficients": (
        "Binomial coefficients appear in counting subsets and in the binomial theorem."
    ),
    "generating_functions": (
        "Generating functions encode counting sequences as coefficients of power series."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["enumerative_combinatorics", "combinations", "generating_functions"],
    "factorial": ["factorial"],
    "permutation": ["permutations", "factorial"],
    "combination": ["combinations"],
    "combination_with_repetition": ["combinations_with_repetition"],
    "circular_permutation": ["circular_permutations"],
    "multinomial": ["multinomial_coefficients"],
    "composition_count": ["integer_compositions"],
    "weak_composition_count": ["weak_compositions"],
    "partition_number": ["integer_partitions"],
    "derangement": ["derangements"],
    "inclusion_exclusion_two": ["inclusion_exclusion"],
    "inclusion_exclusion_three": ["inclusion_exclusion"],
    "stirling_second": ["stirling_numbers"],
    "bell_number": ["bell_numbers", "stirling_numbers"],
    "catalan_number": ["catalan_numbers"],
    "pascal_entry": ["pascal_recurrence", "binomial_coefficients"],
    "binomial_coefficient": ["binomial_coefficients"],
    "generating_coefficient_geometric": ["generating_functions"],
    "generating_coefficient_power": ["generating_functions", "weak_compositions"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "enumerative_combinatorics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
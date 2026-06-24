"""Knowledge base for the Combinatorics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "combinatorics": (
        "Combinatorics studies counting, arrangement, selection, discrete structures, "
        "and finite patterns."
    ),
    "counting": (
        "Counting determines how many valid objects, outcomes, arrangements, or selections exist."
    ),
    "factorial": (
        "Factorial n! is the product of positive integers from 1 to n, with 0!=1."
    ),
    "permutation": (
        "A permutation counts ordered selections without replacement: P(n,r)=n!/(n-r)!."
    ),
    "combination": (
        "A combination counts unordered selections without replacement: C(n,r)=n!/(r!(n-r)!)."
    ),
    "arrangements_with_repetition": (
        "Ordered selections with repetition allowed are counted by n^r."
    ),
    "combinations_with_repetition": (
        "Unordered selections with repetition allowed are counted by C(n+r-1,r), also called stars and bars."
    ),
    "binomial_coefficient": (
        "The binomial coefficient C(n,k) counts k-element subsets of an n-element set."
    ),
    "multinomial_coefficient": (
        "The multinomial coefficient n!/(k1!k2!...km!) counts arrangements of grouped repeated items."
    ),
    "multiplication_rule": (
        "The multiplication rule says independent stages with a,b,c choices give a*b*c total outcomes."
    ),
    "addition_rule": (
        "The addition rule counts alternatives by adding disjoint case counts."
    ),
    "inclusion_exclusion": (
        "Inclusion-exclusion corrects overcounting when sets overlap."
    ),
    "pigeonhole_principle": (
        "The pigeonhole principle says placing more objects than boxes forces some box to contain multiple objects."
    ),
    "derangement": (
        "A derangement is a permutation with no fixed points."
    ),
    "catalan_number": (
        "Catalan numbers count many recursive structures, including balanced parentheses and rooted binary trees."
    ),
    "stirling_numbers": (
        "Stirling numbers of the second kind S(n,k) count partitions of n labeled elements into k nonempty unlabeled blocks."
    ),
    "integer_partitions": (
        "Integer partitions count ways to write n as a sum of positive integers, ignoring order."
    ),
    "power_set": (
        "The power set of an n-element set has 2^n subsets."
    ),
    "subset_counting": (
        "The number of k-element subsets of an n-element set is C(n,k)."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["combinatorics", "counting", "permutation", "combination"],
    "factorial": ["factorial"],
    "permutation": ["permutation", "factorial"],
    "combination": ["combination", "binomial_coefficient"],
    "arrangements_with_repetition": ["arrangements_with_repetition"],
    "combinations_with_repetition": ["combinations_with_repetition"],
    "binomial_coefficient": ["binomial_coefficient", "combination"],
    "multinomial_coefficient": ["multinomial_coefficient"],
    "multiplication_rule": ["multiplication_rule", "counting"],
    "inclusion_exclusion_two": ["inclusion_exclusion"],
    "inclusion_exclusion_three": ["inclusion_exclusion"],
    "pigeonhole_minimum_box": ["pigeonhole_principle"],
    "derangements": ["derangement", "permutation"],
    "catalan_number": ["catalan_number"],
    "stirling_second": ["stirling_numbers"],
    "integer_partitions": ["integer_partitions"],
    "power_set_size": ["power_set"],
    "subsets_of_size": ["subset_counting", "combination"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "combinatorics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Computability Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "computability_theory": (
        "Computability theory studies which problems are solvable by algorithms and which are inherently unsolvable."
    ),
    "computable_function": (
        "A function is computable if some algorithm/Turing machine halts with the correct output on every valid input."
    ),
    "decidable_language": (
        "A language is decidable (recursive) if there exists a machine that halts on every input and decides membership."
    ),
    "recognizable_language": (
        "A language is recognizable (recursively enumerable, semi-decidable) if a machine accepts members and may loop on non-members."
    ),
    "turing_machine": (
        "A Turing machine is an abstract machine with finite control and an unbounded tape, modeling algorithmic computation."
    ),
    "halting_problem": (
        "The halting problem asks whether a machine halts on an input; it is undecidable in general."
    ),
    "many_one_reduction": (
        "A many-one reduction maps instances of A to B computably so answers are preserved; hardness transfers from A to B."
    ),
    "rice_theorem": (
        "Rice's theorem: every nontrivial semantic property of recursively enumerable languages is undecidable."
    ),
    "church_turing_thesis": (
        "The Church-Turing thesis states that effectively computable procedures coincide with Turing-computable functions."
    ),
    "recursive_language": (
        "Recursive language means decidable with guaranteed halting on all inputs."
    ),
    "recursively_enumerable_language": (
        "Recursively enumerable language means recognizable; membership can be confirmed by halting acceptance."
    ),
    "diagonalization": (
        "Diagonalization builds objects differing from each listed algorithm, proving uncomputability and undecidability."
    ),
    "universal_turing_machine": (
        "A universal Turing machine simulates any encoded machine on encoded input."
    ),
    "turing_completeness": (
        "Turing completeness requires the ability to simulate a Turing machine, typically requiring unbounded memory."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["computability_theory"],
    "classify_problem": ["decidable_language", "recognizable_language", "halting_problem"],
    "classify_language": ["recursive_language", "recursively_enumerable_language"],
    "reduction_concept": ["many_one_reduction"],
    "rice_theorem": ["rice_theorem", "recognizable_language"],
    "diagonalization_concept": ["diagonalization", "halting_problem"],
    "universal_tm_concept": ["universal_turing_machine", "turing_machine"],
    "recursive_vs_re": ["recursive_language", "recursively_enumerable_language"],
    "semi_vs_decidable": ["recognizable_language", "decidable_language"],
    "finite_state_vs_turing_complete": ["turing_completeness", "turing_machine"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "computability_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Mathematical Logic Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "mathematical_logic": "Mathematical logic studies formal systems, proofs, reasoning, and the foundations of mathematics.",
    "tautology_check": "A propositional formula is a tautology if it is true under all truth assignments.",
    "satisfiability": "A propositional formula is satisfiable if there exists at least one truth assignment making it true.",
    "truth_table": "Truth table enumerates all possible truth assignments and evaluates the formula for each.",
    "boolean_and": "AND (conjunction, &) is true iff both operands are true.",
    "boolean_or": "OR (disjunction, |) is true iff at least one operand is true.",
    "boolean_not": "NOT (negation, ~) is true iff the operand is false.",
    "boolean_implication": "Implication (→) is false only when antecedent is true and consequent is false.",
    "boolean_xor": "XOR (exclusive or) is true iff exactly one operand is true.",
    "de_morgan_law": "De Morgan laws: ~(A & B) ≡ ~A | ~B and ~(A | B) ≡ ~A & ~B.",
    "dnf": "Disjunctive Normal Form (DNF) is a disjunction of conjunctions of literals.",
    "cnf": "Conjunctive Normal Form (CNF) is a conjunction of disjunctions of literals.",
    "resolution": "Resolution is a rule-based inference: from (A|B) and (~B|C), infer (A|C).",
    "satisfiability_count": "Model count is the number of truth assignments that satisfy a formula.",
    "entailment": "Formula A entails formula B if every model of A is also a model of B.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["mathematical_logic"],
    "tautology_check": ["tautology_check"],
    "satisfiability": ["satisfiability"],
    "truth_table": ["truth_table"],
    "evaluate_formula": ["boolean_and", "boolean_or", "boolean_not", "boolean_implication", "boolean_xor"],
    "de_morgan_equivalence": ["de_morgan_law"],
    "dnf_conversion": ["dnf"],
    "cnf_conversion": ["cnf"],
    "resolution_step": ["resolution"],
    "model_count": ["satisfiability_count"],
    "entailment_check": ["entailment"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "mathematical_logic"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

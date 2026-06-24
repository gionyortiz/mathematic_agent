"""Knowledge base for the Automated Reasoning Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "automated_reasoning": (
        "Automated reasoning uses formal logic and algorithms to derive conclusions, "
        "check proofs, test satisfiability, detect contradictions, and validate entailment."
    ),
    "propositional_logic": (
        "Propositional logic studies statements that are either true or false and combines them "
        "with operators such as and, or, not, implies, and iff."
    ),
    "truth_table": (
        "A truth table evaluates a logical expression under every possible truth assignment."
    ),
    "tautology": (
        "A tautology is a formula that is true under every possible truth assignment."
    ),
    "contradiction": (
        "A contradiction is a formula that is false under every possible truth assignment."
    ),
    "satisfiability": (
        "A formula is satisfiable if at least one truth assignment makes it true."
    ),
    "entailment": (
        "Premises entail a conclusion if every model that satisfies the premises also satisfies the conclusion."
    ),
    "logical_equivalence": (
        "Two formulas are logically equivalent if they have the same truth value under every assignment."
    ),
    "modus_ponens": ("Modus ponens: from P -> Q and P, infer Q."),
    "modus_tollens": ("Modus tollens: from P -> Q and not Q, infer not P."),
    "syllogism": (
        "A syllogism is a structured deductive argument, often using universal rules and specific instances."
    ),
    "horn_clause": (
        "A Horn clause is a logical clause with at most one positive literal and is useful in rule-based reasoning."
    ),
    "forward_chaining": (
        "Forward chaining repeatedly applies rules to known facts until no new facts can be derived."
    ),
    "resolution": (
        "Resolution is a rule of inference that derives new clauses by eliminating complementary literals."
    ),
    "proof_validation": (
        "Proof validation checks whether each proof step follows from earlier steps by allowed inference rules."
    ),
    "consistency": (
        "A set of statements is consistent if it has at least one model and does not force contradiction."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["automated_reasoning", "propositional_logic", "entailment"],
    "truth_table": ["truth_table", "propositional_logic"],
    "tautology_check": ["tautology", "truth_table"],
    "contradiction_check": ["contradiction", "truth_table"],
    "satisfiability_check": ["satisfiability", "truth_table"],
    "entailment_check": ["entailment", "truth_table"],
    "modus_ponens": ["modus_ponens", "entailment"],
    "modus_tollens": ["modus_tollens", "entailment"],
    "syllogism_basic": ["syllogism", "entailment"],
    "forward_chaining": ["forward_chaining", "horn_clause"],
    "horn_clause_goal": ["horn_clause", "forward_chaining"],
    "consistency_check": ["consistency", "satisfiability"],
    "equivalence_check": ["logical_equivalence", "truth_table"],
    "resolution_basic": ["resolution", "proof_validation"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "automated_reasoning"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

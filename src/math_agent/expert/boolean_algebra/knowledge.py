"""Knowledge base for the Boolean Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "boolean_algebra": (
        "Boolean algebra is the algebra of truth values, usually True and False, with operations "
        "such as AND, OR, NOT, NAND, NOR, XOR, and XNOR."
    ),
    "truth_table": (
        "A truth table lists the value of a Boolean expression under every possible assignment of its variables."
    ),
    "and_gate": ("AND outputs True only when all inputs are True."),
    "or_gate": ("OR outputs True when at least one input is True."),
    "not_gate": ("NOT flips a truth value."),
    "nand_gate": (
        "NAND is NOT(AND). NAND is functionally complete, meaning any Boolean circuit can be built from NAND gates alone."
    ),
    "nor_gate": (
        "NOR is NOT(OR). NOR is functionally complete, meaning any Boolean circuit can be built from NOR gates alone."
    ),
    "xor_gate": ("XOR outputs True when inputs are different."),
    "xnor_gate": ("XNOR outputs True when inputs are equal."),
    "de_morgan_laws": (
        "De Morgan laws state: NOT(A AND B)=NOT A OR NOT B, and NOT(A OR B)=NOT A AND NOT B."
    ),
    "boolean_simplification": (
        "Boolean simplification reduces logical expressions using identities such as A AND True=A, "
        "A OR False=A, A AND A=A, and A OR NOT A=True."
    ),
    "minterms": (
        "Minterms correspond to truth-table rows where the expression is True. Their OR gives sum-of-products form."
    ),
    "maxterms": (
        "Maxterms correspond to truth-table rows where the expression is False. Their AND gives product-of-sums form."
    ),
    "sum_of_products": ("Sum-of-products is an OR of AND terms."),
    "product_of_sums": ("Product-of-sums is an AND of OR terms."),
    "tautology": ("A tautology is a Boolean expression that is True under every assignment."),
    "contradiction": ("A contradiction is a Boolean expression that is False under every assignment."),
    "satisfiability": ("A Boolean expression is satisfiable if at least one assignment makes it True."),
    "logic_gates": ("Logic gates are hardware or abstract components implementing Boolean functions."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["boolean_algebra", "logic_gates", "truth_table"],
    "truth_table": ["truth_table", "boolean_algebra"],
    "evaluate_expression": ["boolean_algebra", "truth_table"],
    "and_gate": ["and_gate", "logic_gates"],
    "or_gate": ["or_gate", "logic_gates"],
    "not_gate": ["not_gate", "logic_gates"],
    "nand_gate": ["nand_gate", "logic_gates"],
    "nor_gate": ["nor_gate", "logic_gates"],
    "xor_gate": ["xor_gate", "logic_gates"],
    "xnor_gate": ["xnor_gate", "logic_gates"],
    "demorgan_transform": ["de_morgan_laws", "boolean_simplification"],
    "simplify_basic": ["boolean_simplification"],
    "tautology_check": ["tautology", "truth_table"],
    "contradiction_check": ["contradiction", "truth_table"],
    "satisfiability_check": ["satisfiability", "truth_table"],
    "minterms": ["minterms", "sum_of_products"],
    "maxterms": ["maxterms", "product_of_sums"],
    "gate_description": ["logic_gates"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "boolean_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

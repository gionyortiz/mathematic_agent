"""Knowledge base for the Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "algebra": (
        "Algebra studies symbols, expressions, equations, functions, variables, "
        "and the rules for manipulating mathematical relationships."
    ),
    "simplification": "Simplification rewrites an expression into an equivalent but cleaner form.",
    "expansion": "Expansion distributes products and powers into sums of terms.",
    "factorization": "Factorization rewrites an expression as a product of simpler factors.",
    "equation_solving": "Equation solving finds variable values that make both sides equal.",
    "system_of_equations": (
        "A system of equations is solved by finding values satisfying all equations simultaneously."
    ),
    "inequality_solving": "Inequality solving finds ranges of values that satisfy comparison relations.",
    "substitution": "Substitution replaces variables with values or expressions.",
    "expression_evaluation": "Expression evaluation computes a numeric or simplified value after substitution.",
    "polynomial": "A polynomial is a sum of terms with nonnegative integer powers of variables.",
    "roots": "Roots are values that make an expression equal to zero.",
    "polynomial_degree": "The degree of a polynomial is the highest exponent of the selected variable.",
    "symbolic_verification": (
        "Symbolic verification checks whether two expressions are equivalent by simplifying their difference."
    ),
}

RELATED: dict[str, list[str]] = {
    "simplify": ["simplification", "symbolic_verification"],
    "expand": ["expansion", "symbolic_verification"],
    "factor": ["factorization", "symbolic_verification"],
    "solve": ["equation_solving", "roots"],
    "system": ["system_of_equations", "equation_solving"],
    "inequality": ["inequality_solving"],
    "evaluate": ["expression_evaluation", "substitution"],
    "substitute": ["substitution", "expression_evaluation"],
    "roots": ["roots", "factorization"],
    "degree": ["polynomial_degree", "polynomial"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]


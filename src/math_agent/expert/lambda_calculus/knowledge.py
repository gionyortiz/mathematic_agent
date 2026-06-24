"""Knowledge base for the Lambda Calculus Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "lambda_calculus": (
        "Lambda calculus is a formal system based on variable binding and substitution, "
        "used to model computation with function abstraction and application."
    ),
    "alpha_conversion": "Alpha conversion renames bound variables without changing meaning.",
    "beta_reduction": "Beta reduction applies a function abstraction to an argument via substitution.",
    "eta_reduction": "Eta reduction captures extensionality: λx.(f x) -> f when x is not free in f.",
    "free_bound_variables": "A variable is free if it appears outside the scope of its binder.",
    "church_encoding": "Church encodings represent data structures and numerals as higher-order functions.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["lambda_calculus"],
    "free_variables": ["free_bound_variables"],
    "bound_variables": ["free_bound_variables"],
    "is_abstraction": ["lambda_calculus"],
    "is_application": ["lambda_calculus"],
    "alpha_convert": ["alpha_conversion"],
    "beta_reduce": ["beta_reduction"],
    "beta_normal_form": ["beta_reduction"],
    "eta_reduce": ["eta_reduction"],
    "combinator_check": ["lambda_calculus"],
    "church_numeral": ["church_encoding"],
    "church_successor": ["church_encoding", "beta_reduction"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "lambda_calculus"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

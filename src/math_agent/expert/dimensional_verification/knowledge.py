"""Knowledge base for the Dimensional Verification Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "dimensional_verification": (
        "Dimensional verification checks whether formulas, equations, simulation expressions, "
        "and engineering models are dimensionally consistent before they are trusted."
    ),
    "equation_verification": (
        "Equation verification compares the base dimensions of the left and right sides of an equation."
    ),
    "term_homogeneity": "Terms being added or subtracted must have identical dimensions.",
    "dimensionless_argument": (
        "Arguments to exponential, logarithmic, and trigonometric functions must be dimensionless."
    ),
    "named_law_verification": (
        "Named law verification checks known physical laws against their expected dimensions."
    ),
    "residual_dimension": (
        "Residual-dimension checking validates that a model residual or expression has the expected output dimension."
    ),
    "dimension_schema": "A dimension schema assigns a declared dimension to each simulation or formula variable.",
    "formula_audit": "Formula auditing produces a PASS/FAIL dimensional verdict and diagnostics for a named formula.",
    "simulation_preflight": (
        "A simulation preflight check validates dimensional consistency before numerical execution."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["dimensional_verification"],
    "verify_equation": ["equation_verification", "dimensional_verification"],
    "verify_term_homogeneity": ["term_homogeneity", "dimensional_verification"],
    "verify_dimensionless": ["dimensionless_argument", "dimensional_verification"],
    "verify_dimensionless_argument": ["dimensionless_argument", "dimensional_verification"],
    "verify_named_law": ["named_law_verification", "dimensional_verification"],
    "residual_dimension": ["residual_dimension", "simulation_preflight"],
    "schema_check": ["dimension_schema", "simulation_preflight"],
    "parse_dimension": ["dimension_schema"],
    "compare_dimension_strings": ["equation_verification"],
    "audit_formula": ["formula_audit", "simulation_preflight"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "dimensional_verification"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
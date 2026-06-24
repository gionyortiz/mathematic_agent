"""Top-level mirror tests for Mathematical Logic expert."""

from __future__ import annotations

from src.math_agent.expert.mathematical_logic.test_mathematical_logic import (  # noqa: F401
    expert,
    test_cnf_conversion,
    test_de_morgan_equivalence,
    test_definition,
    test_dnf_conversion,
    test_entailment_false,
    test_entailment_true,
    test_evaluate_formula_false,
    test_evaluate_formula_true,
    test_model_count_none,
    test_model_count_some,
    test_satisfiability_false,
    test_satisfiability_true,
    test_tautology_check_false,
    test_tautology_check_true,
    test_truth_table,
)

__all__ = [
    "expert",
    "test_definition",
    "test_tautology_check_true",
    "test_tautology_check_false",
    "test_satisfiability_true",
    "test_satisfiability_false",
    "test_truth_table",
    "test_evaluate_formula_true",
    "test_evaluate_formula_false",
    "test_de_morgan_equivalence",
    "test_dnf_conversion",
    "test_cnf_conversion",
    "test_model_count_none",
    "test_model_count_some",
    "test_entailment_true",
    "test_entailment_false",
]

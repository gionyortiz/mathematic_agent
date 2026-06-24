"""Top-level mirror tests for Mathematical Economics expert."""

from __future__ import annotations

from src.math_agent.expert.mathematical_economics.test_mathematical_economics import (  # noqa: F401
    expert,
    test_cobb_douglas_output,
    test_consumer_surplus_linear,
    test_cournot_duopoly_quantity,
    test_crra_utility,
    test_definition,
    test_fisher_real_rate,
    test_gdp_deflator_inflation,
    test_invalid_crra_gamma_one,
    test_invalid_elasticity_no_price_change,
    test_present_value_annuity,
    test_price_elasticity_midpoint,
    test_solow_steady_state,
)

__all__ = [
    "expert",
    "test_definition",
    "test_cobb_douglas_output",
    "test_price_elasticity_midpoint",
    "test_consumer_surplus_linear",
    "test_cournot_duopoly_quantity",
    "test_fisher_real_rate",
    "test_present_value_annuity",
    "test_crra_utility",
    "test_solow_steady_state",
    "test_gdp_deflator_inflation",
    "test_invalid_crra_gamma_one",
    "test_invalid_elasticity_no_price_change",
]

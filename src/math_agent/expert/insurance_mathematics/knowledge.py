"""Knowledge base for the Insurance Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "insurance_mathematics": (
        "Insurance mathematics applies probability, statistics, finance, and actuarial modeling to price, reserve, "
        "measure, and manage uncertain insurance losses."
    ),
    "actuarial_science": (
        "Actuarial science uses mathematics and statistics to assess insurance, pension, finance, mortality, and risk problems."
    ),
    "loss_distribution": (
        "A loss distribution describes possible claim or aggregate loss amounts and their probabilities."
    ),
    "expected_loss": (
        "Expected loss is the probability-weighted average loss."
    ),
    "premium": (
        "A premium is the price charged for insurance coverage."
    ),
    "pure_premium": (
        "Pure premium is expected loss per exposure, excluding expenses, profit, and risk loadings."
    ),
    "gross_premium": (
        "Gross premium includes expected losses plus provisions for expenses, profit, contingencies, and risk margin."
    ),
    "premium_principle": (
        "A premium principle maps a loss distribution to a premium, often adding a loading to the expected loss."
    ),
    "loss_ratio": (
        "Loss ratio is losses divided by earned premium."
    ),
    "expense_ratio": (
        "Expense ratio is underwriting expenses divided by premium."
    ),
    "combined_ratio": (
        "Combined ratio is loss ratio plus expense ratio, or (losses+expenses)/premium."
    ),
    "claim_frequency": (
        "Claim frequency is the number of claims per exposure unit."
    ),
    "claim_severity": (
        "Claim severity is average loss amount per claim."
    ),
    "burning_cost": (
        "Burning cost is historical losses divided by exposure."
    ),
    "aggregate_loss": (
        "Aggregate loss is the total loss over a portfolio or time period, often modeled as a sum of claim severities."
    ),
    "compound_poisson": (
        "For a compound Poisson aggregate S, E[S]=lambda E[X] and Var(S)=lambda E[X^2]."
    ),
    "deductible": (
        "A deductible is the portion of loss retained by the insured before insurance payment begins."
    ),
    "policy_limit": (
        "A policy limit caps the insurer's payment."
    ),
    "coinsurance": (
        "Coinsurance shares covered losses by multiplying them by a specified participation fraction."
    ),
    "limited_expected_value": (
        "Limited expected value is E[min(X, limit)]."
    ),
    "stop_loss_reinsurance": (
        "Stop-loss reinsurance pays max(aggregate loss minus retention, 0)."
    ),
    "increased_limit_factor": (
        "An increased limit factor compares limited expected values at two limits."
    ),
    "credibility": (
        "Credibility blends experience data and manual or prior estimates, often using Z*experience+(1-Z)*manual."
    ),
    "present_value": (
        "Present value discounts future payments using compound interest."
    ),
    "annuity": (
        "An annuity is a sequence of payments valued using interest discounting."
    ),
    "term_life_insurance": (
        "Term life insurance pays a benefit if death occurs during the term."
    ),
    "survival_probability": (
        "If q is the one-period death probability, survival probability is p=1-q."
    ),
    "value_at_risk": (
        "Value-at-risk is a quantile of the loss distribution at a chosen confidence level."
    ),
    "tail_value_at_risk": (
        "Tail value-at-risk measures average tail loss beyond or at the VaR threshold."
    ),
    "coefficient_of_variation": (
        "Coefficient of variation is standard deviation divided by mean."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["insurance_mathematics", "actuarial_science", "premium"],
    "expected_loss": ["expected_loss", "loss_distribution"],
    "loss_variance": ["loss_distribution"],
    "pure_premium": ["pure_premium", "expected_loss"],
    "gross_premium": ["gross_premium", "premium"],
    "premium_loading": ["premium_principle"],
    "variance_premium_principle": ["premium_principle"],
    "stddev_premium_principle": ["premium_principle"],
    "loss_ratio": ["loss_ratio"],
    "expense_ratio": ["expense_ratio"],
    "combined_ratio": ["combined_ratio", "loss_ratio", "expense_ratio"],
    "claim_frequency": ["claim_frequency"],
    "claim_severity": ["claim_severity"],
    "burning_cost": ["burning_cost"],
    "aggregate_mean": ["aggregate_loss", "claim_frequency", "claim_severity"],
    "poisson_aggregate_moments": ["compound_poisson", "aggregate_loss"],
    "deductible_payment": ["deductible"],
    "limit_payment": ["policy_limit"],
    "indemnity_payment": ["deductible", "policy_limit", "coinsurance"],
    "expected_deductible_payment": ["deductible", "expected_loss"],
    "expected_limited_payment": ["limited_expected_value"],
    "stop_loss_payment": ["stop_loss_reinsurance"],
    "expected_stop_loss": ["stop_loss_reinsurance"],
    "increased_limit_factor": ["increased_limit_factor", "limited_expected_value"],
    "credibility_factor": ["credibility"],
    "credibility_premium": ["credibility"],
    "present_value": ["present_value"],
    "future_value": ["present_value"],
    "annuity_immediate": ["annuity", "present_value"],
    "annuity_due": ["annuity", "present_value"],
    "survival_probability_one_period": ["survival_probability"],
    "one_year_term_life_premium": ["term_life_insurance", "present_value"],
    "n_year_term_life_premium": ["term_life_insurance", "present_value"],
    "empirical_var": ["value_at_risk"],
    "empirical_tvar": ["tail_value_at_risk", "value_at_risk"],
    "coefficient_of_variation": ["coefficient_of_variation"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "insurance_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Actuarial Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "actuarial_mathematics": (
        "Actuarial mathematics quantifies financial risk using probability, "
        "present value, survival, mortality, discounting, reserves, premiums, "
        "insurance benefits, annuities, and risk loading."
    ),
    "present_value": "Present value discounts future cash flows to today using PV = C * v^t.",
    "future_value": "Future value accumulates money forward using FV = C(1+i)^t.",
    "discount_factor": "The discount factor is v = 1/(1+i).",
    "force_of_interest": "The force of interest δ relates to effective interest by δ = ln(1+i).",
    "effective_interest": "Effective interest from force is i = exp(δ) - 1.",
    "annuity": "An annuity is a stream of payments.",
    "annuity_immediate": "An annuity-immediate pays at the end of each period.",
    "annuity_due": "An annuity-due pays at the beginning of each period.",
    "perpetuity": "A perpetuity is an annuity that continues forever.",
    "insurance": "Insurance pricing uses expected present value of benefits and expenses plus risk loading.",
    "life_insurance": "Life insurance pays a benefit contingent on death.",
    "single_net_premium": "A single net premium is the expected present value of future benefits.",
    "premium": "Premiums fund expected claims, expenses, capital, risk margin, and profit.",
    "pure_premium": "Pure premium is expected loss cost, commonly frequency times severity.",
    "loaded_premium": "Loaded premium adds expenses, profit, capital cost, or risk margin.",
    "loss_ratio": "Loss ratio is claims divided by premiums.",
    "mortality": "Mortality rate q describes chance of death in a period.",
    "survival": "Survival probability under constant q is (1-q)^n.",
    "mortality_probability": "Mortality over n periods is 1 - (1-q)^n.",
    "life_expectancy": "A simple constant-q discrete life expectancy approximation is E[T] = 1/q.",
    "reserve": "A reserve is money set aside to meet future policy obligations.",
    "prospective_reserve": "Prospective reserve equals PV future benefits minus PV future premiums.",
    "retrospective_reserve": "Retrospective reserve accumulates past premiums minus past claims and expenses.",
    "life_table": "A life table tracks lives, deaths, mortality rates, and survival probabilities by age.",
    "risk_loading": "Risk loading adds a margin for volatility, uncertainty, capital cost, and profit.",
    "credibility": "Credibility theory blends individual experience with collective experience.",
    "ruin_theory": "Ruin theory studies the probability that insurer surplus becomes negative.",
}

RELATED: dict[str, list[str]] = {
    "present_value": ["present_value", "discount_factor"],
    "future_value": ["future_value", "discount_factor"],
    "discount_factor": ["discount_factor", "present_value"],
    "force_of_interest": ["force_of_interest", "effective_interest"],
    "effective_interest_from_force": ["effective_interest", "force_of_interest"],
    "annuity_immediate_present_value": ["annuity", "annuity_immediate", "present_value"],
    "annuity_due_present_value": ["annuity", "annuity_due", "annuity_immediate"],
    "perpetuity_present_value": ["perpetuity", "annuity", "present_value"],
    "single_period_life_insurance_premium": ["life_insurance", "single_net_premium", "premium", "mortality"],
    "loaded_premium": ["loaded_premium", "pure_premium", "risk_loading"],
    "pure_premium": ["pure_premium", "premium", "insurance"],
    "loss_ratio": ["loss_ratio", "insurance", "premium"],
    "survival_probability": ["survival", "mortality"],
    "mortality_probability": ["mortality_probability", "mortality", "survival"],
    "life_expectancy_constant_q": ["life_expectancy", "mortality", "life_table"],
    "prospective_reserve": ["prospective_reserve", "reserve", "present_value", "insurance"],
    "reserve": ["reserve", "prospective_reserve", "retrospective_reserve"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "actuarial_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
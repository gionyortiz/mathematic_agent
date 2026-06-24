"""Knowledge base for the Martingales Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "martingales": "A martingale is a stochastic process (X_n) such that E[X_{n+1} | F_n] = X_n.",
    "conditional_expectation_two_outcomes": "For two outcomes x_up and x_down with probability p for up, E[X] = p*x_up + (1-p)*x_down.",
    "martingale_step_check": "A one-step martingale check verifies whether conditional expected next value equals current value.",
    "fair_game_expected_total": "In repeated independent fair/biased games, expected total gain is n times expected one-step gain.",
    "doob_maximal_inequality_bound": "For nonnegative submartingale, P(max_{k<=n} X_k >= a) <= E[X_n]/a for a>0.",
    "azuma_hoeffding_bound": "If martingale differences are bounded by c, then P(|X_n-X_0| >= t) <= 2 exp(-t^2/(2 n c^2)).",
    "optional_stopping_expectation": "Under standard optional-stopping conditions for martingales, E[X_tau] = E[X_0].",
    "quadratic_variation_symmetric_rw": "For symmetric random walk with unit steps, predictable quadratic variation after n steps is n.",
    "predictable_increment_mean": "Martingale increments satisfy conditional mean zero.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["martingales"],
    "conditional_expectation_two_outcomes": ["conditional_expectation_two_outcomes"],
    "martingale_step_check": ["martingale_step_check"],
    "fair_game_expected_total": ["fair_game_expected_total"],
    "doob_maximal_inequality_bound": ["doob_maximal_inequality_bound"],
    "azuma_hoeffding_bound": ["azuma_hoeffding_bound"],
    "optional_stopping_expectation": ["optional_stopping_expectation"],
    "quadratic_variation_symmetric_rw": ["quadratic_variation_symmetric_rw"],
    "predictable_increment_mean": ["predictable_increment_mean"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "martingales"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

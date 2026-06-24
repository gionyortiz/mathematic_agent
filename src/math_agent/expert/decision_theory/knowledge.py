"""Knowledge base for the Decision Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "decision_theory": (
        "Decision theory studies rational choice under uncertainty by combining outcomes, "
        "probabilities, preferences, and decision criteria."
    ),
    "expected_value": (
        "Expected value is the probability-weighted average outcome."
    ),
    "expected_utility": (
        "Expected utility is the probability-weighted average of utility values."
    ),
    "bayes_rule": (
        "Bayes rule updates beliefs from prior probabilities using evidence likelihoods."
    ),
    "decision_matrix": (
        "A decision matrix maps actions (rows) to payoffs under states of nature (columns)."
    ),
    "maximin": (
        "Maximin selects the action with the best worst-case payoff."
    ),
    "maximax": (
        "Maximax selects the action with the best best-case payoff."
    ),
    "laplace": (
        "Laplace criterion assumes equal state probabilities when none are known."
    ),
    "hurwicz": (
        "Hurwicz criterion blends optimism and pessimism using alpha between 0 and 1."
    ),
    "regret": (
        "Regret compares each action to the best payoff in each state."
    ),
    "minimax_regret": (
        "Minimax regret chooses the action that minimizes the maximum regret."
    ),
    "evpi": (
        "Expected value of perfect information is the gain from knowing the true state before acting."
    ),
    "expected_loss": (
        "Expected loss is the probability-weighted average loss."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["decision_theory"],
    "expected_value": ["expected_value", "decision_theory"],
    "expected_utility": ["expected_utility", "decision_theory"],
    "decision_expected_value": ["decision_matrix", "expected_value"],
    "maximin": ["maximin", "decision_matrix"],
    "maximax": ["maximax", "decision_matrix"],
    "laplace": ["laplace", "decision_matrix"],
    "hurwicz": ["hurwicz", "decision_matrix"],
    "regret_table": ["regret", "decision_matrix"],
    "minimax_regret": ["minimax_regret", "regret"],
    "evpi": ["evpi", "expected_value"],
    "expected_loss": ["expected_loss", "decision_theory"],
    "bayes_posterior": ["bayes_rule", "decision_theory"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "decision_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

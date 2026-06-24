"""Knowledge base for the Markov Chains Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "markov_chains": "A Markov chain is a stochastic process where the next state depends only on the current state.",
    "one_step_distribution": "One-step distribution is pi_1 = pi_0 P.",
    "n_step_distribution": "n-step distribution is pi_n = pi_0 P^n.",
    "stationary_two_state": "For two-state chain with p01 and p10, stationary distribution is [p10/(p01+p10), p01/(p01+p10)].",
    "expected_return_time": "Mean recurrence time for state i is 1/pi_i when pi_i is stationary probability of state i.",
    "path_probability": "Path probability is the product of transition probabilities along the state sequence.",
    "spectral_gap_two_state": "For two-state chain, second eigenvalue is lambda_2 = 1 - p01 - p10, spectral gap is 1 - |lambda_2|.",
    "total_variation_distance": "Total variation distance between distributions p and q is 0.5 * sum_i |p_i - q_i|.",
    "expected_absorption_steps_geometric": "If absorption probability per step is r, expected steps to absorption is 1/r (geometric).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["markov_chains"],
    "one_step_distribution": ["one_step_distribution"],
    "n_step_distribution": ["n_step_distribution"],
    "stationary_two_state": ["stationary_two_state"],
    "expected_return_time": ["expected_return_time"],
    "path_probability": ["path_probability"],
    "spectral_gap_two_state": ["spectral_gap_two_state"],
    "total_variation_distance": ["total_variation_distance"],
    "expected_absorption_steps_geometric": ["expected_absorption_steps_geometric"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "markov_chains"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

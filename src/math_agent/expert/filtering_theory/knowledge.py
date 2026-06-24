"""Knowledge base for the Filtering Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "filtering_theory": (
        "Filtering theory estimates hidden states from noisy observations over time."
    ),
    "bayes_filter": "Bayes filtering alternates prediction with update using likelihood and prior belief.",
    "kalman_filter": "Kalman filtering gives optimal linear-Gaussian state estimates via recursive updates.",
    "innovation": "Innovation is measurement residual: observed minus predicted measurement.",
    "kalman_gain": "Kalman gain balances model uncertainty and measurement noise.",
    "moving_average": "A moving average smooths data by averaging a local window.",
    "exponential_smoothing": "Exponential smoothing uses weighted recursion s_t = alpha x_t + (1-alpha) s_{t-1}.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["filtering_theory", "bayes_filter"],
    "bayes_binary_update": ["bayes_filter"],
    "kalman_scalar_predict": ["kalman_filter"],
    "kalman_scalar_update": ["kalman_filter", "kalman_gain", "innovation"],
    "innovation": ["innovation"],
    "moving_average": ["moving_average"],
    "exponential_smoothing_step": ["exponential_smoothing"],
    "steady_state_scalar_gain": ["kalman_gain"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "filtering_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
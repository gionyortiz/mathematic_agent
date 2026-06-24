"""Knowledge base for the Chaos Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "chaos_theory": (
        "Chaos theory studies deterministic systems whose long-term behavior can become highly sensitive "
        "to initial conditions, making precise long-term prediction difficult even without randomness."
    ),
    "deterministic_chaos": (
        "Deterministic chaos occurs when a system follows deterministic laws but exhibits irregular, "
        "unpredictable-looking behavior due to nonlinear sensitivity."
    ),
    "sensitive_dependence": (
        "Sensitive dependence on initial conditions means tiny differences in starting state can grow rapidly over time."
    ),
    "butterfly_effect": (
        "The butterfly effect is the popular name for sensitive dependence, where small changes can lead to large outcomes."
    ),
    "strange_attractor": ("A strange attractor is an attracting set with fractal structure and chaotic trajectories."),
    "lyapunov_exponent": (
        "A Lyapunov exponent measures the average exponential rate at which nearby trajectories separate."
    ),
    "logistic_map": (
        "The logistic map x[n+1]=r x[n](1-x[n]) is a classic one-dimensional map that shows fixed points, "
        "period doubling, and chaos as r varies."
    ),
    "tent_map": (
        "The tent map is a piecewise linear map often used as a simple model of chaotic stretching and folding."
    ),
    "doubling_map": ("The doubling map x[n+1]=2x[n] mod 1 shifts binary digits and is chaotic on the unit interval."),
    "lorenz_system": (
        "The Lorenz system is a continuous nonlinear system famous for its butterfly-shaped strange attractor."
    ),
    "bifurcation_route_to_chaos": (
        "A route to chaos describes how system behavior transitions from order to chaos as a parameter changes."
    ),
    "period_doubling": (
        "Period doubling occurs when an attracting orbit doubles its period repeatedly, often leading to chaos."
    ),
    "feigenbaum_constants": ("Feigenbaum constants describe universal scaling in period-doubling routes to chaos."),
    "fractal_dimension": (
        "Fractal dimension measures how detail scales with magnification, often giving non-integer dimensions."
    ),
    "box_counting_dimension": ("Box-counting dimension approximates fractal dimension using D~log(N(epsilon))/log(1/epsilon)."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["chaos_theory", "deterministic_chaos", "sensitive_dependence"],
    "logistic_map_iteration": ["logistic_map", "bifurcation_route_to_chaos"],
    "logistic_fixed_points": ["logistic_map"],
    "logistic_fixed_point_stability": ["logistic_map", "period_doubling"],
    "logistic_lyapunov": ["lyapunov_exponent", "logistic_map"],
    "orbit_divergence_logistic": ["sensitive_dependence", "logistic_map"],
    "tent_map_iteration": ["tent_map", "deterministic_chaos"],
    "doubling_map_iteration": ["doubling_map", "deterministic_chaos"],
    "lorenz_derivatives": ["lorenz_system", "strange_attractor"],
    "logistic_bifurcation_regime": ["bifurcation_route_to_chaos", "period_doubling", "logistic_map"],
    "feigenbaum_constants": ["feigenbaum_constants", "period_doubling"],
    "box_counting_dimension": ["box_counting_dimension", "fractal_dimension"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "chaos_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

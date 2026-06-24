"""Knowledge base for the Laplace Transform Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "laplace_transform": (
        "The Laplace transform maps time-domain functions into the complex-frequency domain, "
        "turning differential equations into algebraic equations."
    ),
    "inverse_laplace": "The inverse Laplace transform reconstructs a time-domain function from F(s).",
    "linearity": "Laplace transform is linear: L{a f + b g} = a L{f} + b L{g}.",
    "time_shift": "L{u(t-a)f(t-a)} = e^{-as}F(s).",
    "frequency_shift": "L{e^{at}f(t)} = F(s-a).",
    "initial_value_theorem": "If conditions hold, f(0+) = lim_{s->infinity} s F(s).",
    "final_value_theorem": "If poles of sF(s) are in left half-plane except maybe at 0, f(infinity)=lim_{s->0} sF(s).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["laplace_transform"],
    "laplace_constant": ["laplace_transform", "linearity"],
    "laplace_power": ["laplace_transform"],
    "laplace_exponential": ["laplace_transform", "frequency_shift"],
    "laplace_sine": ["laplace_transform"],
    "laplace_cosine": ["laplace_transform"],
    "laplace_hyperbolic_sine": ["laplace_transform"],
    "laplace_hyperbolic_cosine": ["laplace_transform"],
    "laplace_derivative_property": ["laplace_transform"],
    "laplace_integral_property": ["laplace_transform"],
    "laplace_time_shift": ["time_shift"],
    "laplace_frequency_shift": ["frequency_shift"],
    "inverse_laplace": ["inverse_laplace"],
    "partial_fraction_linear": ["inverse_laplace"],
    "initial_value_theorem": ["initial_value_theorem"],
    "final_value_theorem": ["final_value_theorem"],
    "roc_exponential": ["laplace_transform"],
    "damping_ratio_from_quadratic": ["laplace_transform"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "laplace_transform"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Finite Difference Methods expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "finite_difference_methods": (
        "Finite difference methods approximate derivatives and differential operators using function values on a grid."
    ),
    "first_derivative": "Forward, backward, and central differences approximate first derivatives using nearby grid values.",
    "second_derivative": "The central second-difference formula uses f(x-h), f(x), and f(x+h) over h^2.",
    "heat_stability": "For explicit 1D heat stepping, stability requires r = alpha*dt/dx^2 <= 1/2.",
    "poisson_matrix": "The 1D Poisson finite-difference matrix is tridiagonal with 2/h^2 on the diagonal and -1/h^2 off-diagonal.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["finite_difference_methods"],
    "forward_difference": ["first_derivative"],
    "backward_difference": ["first_derivative"],
    "central_difference": ["first_derivative"],
    "second_derivative_central": ["second_derivative"],
    "explicit_heat_stability": ["heat_stability"],
    "poisson_1d_matrix": ["poisson_matrix"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "finite_difference_methods"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
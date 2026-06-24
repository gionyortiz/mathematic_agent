"""Knowledge base for the Bifurcation Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "bifurcation_theory": (
        "Bifurcation theory studies qualitative changes in the behavior of dynamical systems "
        "as parameters vary. It identifies critical parameter values where equilibria, stability, "
        "or periodic behavior changes."
    ),
    "equilibrium_point": (
        "An equilibrium point of dx/dt=f(x) is a point x* where f(x*)=0."
    ),
    "stability": (
        "In a one-dimensional continuous system, an equilibrium x* is locally stable when f'(x*)<0 "
        "and unstable when f'(x*)>0."
    ),
    "critical_parameter": (
        "A critical parameter is a parameter value where system behavior changes qualitatively."
    ),
    "saddle_node_bifurcation": (
        "A saddle-node bifurcation occurs when two equilibria collide and annihilate or are created. "
        "A standard normal form is dx/dt=r+x² or dx/dt=r-x²."
    ),
    "transcritical_bifurcation": (
        "A transcritical bifurcation occurs when two equilibria exchange stability. "
        "A standard normal form is dx/dt=rx-x²."
    ),
    "pitchfork_bifurcation": (
        "A pitchfork bifurcation occurs when one equilibrium branches into multiple equilibria. "
        "A standard supercritical normal form is dx/dt=rx-x³."
    ),
    "hopf_bifurcation": (
        "A Hopf bifurcation occurs when a complex conjugate pair of eigenvalues crosses the imaginary axis, "
        "often creating or destroying a limit cycle."
    ),
    "phase_line": (
        "A phase line is a one-dimensional diagram showing equilibrium points and flow direction between them."
    ),
    "logistic_map": (
        "The logistic map x_{n+1}=r x_n(1-x_n) is a discrete nonlinear system with fixed points, "
        "period doubling, and chaotic regimes depending on r."
    ),
    "jacobian_stability": (
        "For continuous systems, local stability near an equilibrium can be studied using the Jacobian eigenvalues."
    ),
    "normal_form": (
        "A normal form is a simplified local equation that captures the essential behavior near a bifurcation."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["bifurcation_theory", "critical_parameter", "normal_form"],
    "equilibria_1d": ["equilibrium_point", "phase_line"],
    "stability_1d_at_parameter": ["stability", "equilibrium_point"],
    "classify_normal_form": [
        "normal_form",
        "saddle_node_bifurcation",
        "transcritical_bifurcation",
        "pitchfork_bifurcation",
    ],
    "critical_parameter_known": ["critical_parameter", "normal_form"],
    "logistic_map_fixed_points": ["logistic_map", "equilibrium_point"],
    "logistic_map_stability": ["logistic_map", "stability"],
    "jacobian_eigenvalue_stability": ["jacobian_stability", "hopf_bifurcation"],
    "phase_line_1d": ["phase_line", "stability", "equilibrium_point"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "bifurcation_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

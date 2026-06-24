"""Knowledge base for the Asymptotic Analysis Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "asymptotic_analysis": (
        "Asymptotic analysis studies the behavior of functions as an input grows large, "
        "especially growth rates, approximations, limits, and complexity classes."
    ),
    "big_o": (
        "Big-O notation gives an asymptotic upper bound. f(n)=O(g(n)) means f grows no faster "
        "than a constant multiple of g for sufficiently large n."
    ),
    "big_omega": (
        "Big-Omega notation gives an asymptotic lower bound. f(n)=Omega(g(n)) means f grows at least "
        "as fast as a constant multiple of g for sufficiently large n."
    ),
    "big_theta": (
        "Big-Theta notation gives a tight asymptotic bound. f(n)=Theta(g(n)) means f is both O(g) and Omega(g)."
    ),
    "little_o": (
        "little-o notation means strictly smaller growth: f(n)=o(g(n)) iff lim f(n)/g(n)=0."
    ),
    "asymptotic_equivalence": ("Asymptotic equivalence f~g means lim f(n)/g(n)=1."),
    "dominant_term": (
        "The dominant term is the term that grows fastest as the variable approaches infinity."
    ),
    "growth_rate": (
        "Growth-rate comparison often uses the limit of f(n)/g(n) as n approaches infinity."
    ),
    "algorithm_complexity": (
        "Algorithm complexity classifies time or space usage as input size grows."
    ),
    "master_theorem": (
        "The Master Theorem estimates recurrences of form T(n)=aT(n/b)+Theta(n^d)."
    ),
    "stirling_approximation": (
        "Stirling approximation estimates factorials: n! ~ sqrt(2pi n)(n/e)^n."
    ),
    "harmonic_asymptotic": ("The harmonic number satisfies H_n = log(n)+gamma+O(1/n)."),
    "limit_ratio": (
        "The limit-ratio method compares growth by computing lim f(n)/g(n)."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["asymptotic_analysis", "big_o", "big_theta", "little_o"],
    "dominant_term": ["dominant_term", "growth_rate"],
    "big_o_polynomial": ["big_o", "dominant_term"],
    "growth_comparison": ["growth_rate", "limit_ratio"],
    "limit_ratio": ["limit_ratio", "growth_rate"],
    "asymptotic_equivalence": ["asymptotic_equivalence", "limit_ratio"],
    "little_o_check": ["little_o", "limit_ratio"],
    "theta_check": ["big_theta", "limit_ratio"],
    "complexity_classification": ["algorithm_complexity", "big_o"],
    "master_theorem": ["master_theorem", "algorithm_complexity"],
    "stirling_approximation": ["stirling_approximation"],
    "harmonic_approximation": ["harmonic_asymptotic"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "asymptotic_analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

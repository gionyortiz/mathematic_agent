"""Knowledge base for the Analysis Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "analysis": (
        "Mathematical analysis studies limits, continuity, convergence, infinite processes, "
        "functions, sequences, series, and rigorous foundations of calculus."
    ),
    "real_analysis": (
        "Real analysis studies real numbers, real-valued functions, limits, continuity, "
        "differentiation, integration, sequences, and series with rigorous proofs."
    ),
    "complex_analysis": (
        "Complex analysis studies functions of complex variables, holomorphic functions, "
        "contour integration, residues, analytic continuation, and conformal maps."
    ),
    "functional_analysis": (
        "Functional analysis studies vector spaces of functions, normed spaces, Banach spaces, "
        "Hilbert spaces, and linear operators."
    ),
    "epsilon_delta": (
        "Epsilon-delta reasoning formalizes limits: f(x) approaches L as x approaches a "
        "when for every epsilon > 0 there exists delta > 0 controlling the error."
    ),
    "limit": (
        "A limit describes the value a function or sequence approaches as the input approaches "
        "a point or infinity."
    ),
    "continuity": (
        "A function is continuous at a point when the function value equals the limit at that point."
    ),
    "convergence": (
        "Convergence means a sequence or series approaches a finite value under a specified limiting process."
    ),
    "sequence": ("A sequence is an ordered list of values indexed by natural numbers."),
    "series": ("A series is a sum of sequence terms, often studied through convergence tests."),
    "geometric_series": ("A geometric series Sigma r^n converges when |r| < 1."),
    "p_series": ("A p-series Sigma 1/n^p converges exactly when p > 1."),
    "ratio_test": (
        "The ratio test uses L = lim |a_(n+1)/a_n|. If L < 1, the series converges absolutely."
    ),
    "absolute_convergence": (
        "A series converges absolutely when the series of absolute values converges."
    ),
    "supremum": ("The supremum is the least upper bound of a set."),
    "infimum": ("The infimum is the greatest lower bound of a set."),
    "boundedness": (
        "A set is bounded above if it has an upper bound and bounded below if it has a lower bound."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["analysis", "real_analysis", "limit"],
    "limit": ["limit", "epsilon_delta"],
    "continuity_at_point": ["continuity", "limit"],
    "sequence_limit": ["sequence", "convergence", "limit"],
    "geometric_series_test": ["geometric_series", "series", "convergence"],
    "p_series_test": ["p_series", "series", "convergence"],
    "ratio_test_concept": ["ratio_test", "absolute_convergence"],
    "absolute_convergence_concept": ["absolute_convergence", "series"],
    "supremum_finite_set": ["supremum", "boundedness"],
    "infimum_finite_set": ["infimum", "boundedness"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

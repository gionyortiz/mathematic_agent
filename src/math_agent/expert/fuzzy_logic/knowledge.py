"""Knowledge base for the Fuzzy Logic expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "fuzzy_logic": (
        "Fuzzy logic extends Boolean logic by allowing graded truth values in [0,1], enabling reasoning with vagueness and linguistic uncertainty."
    ),
    "membership_function": (
        "A membership function maps a crisp value to a degree of belonging in a fuzzy set, typically between 0 and 1."
    ),
    "triangular_membership": (
        "Triangular membership uses parameters (a,b,c): rises linearly from a to b, then falls linearly to c."
    ),
    "trapezoidal_membership": (
        "Trapezoidal membership uses (a,b,c,d): linear rise, plateau, then linear fall."
    ),
    "gaussian_membership": (
        "Gaussian membership is exp(-((x-mu)^2)/(2*sigma^2)), yielding smooth bell-shaped degrees."
    ),
    "fuzzy_and": "Common fuzzy AND uses min(mu1, mu2).",
    "fuzzy_or": "Common fuzzy OR uses max(mu1, mu2).",
    "fuzzy_not": "Common fuzzy NOT uses 1 - mu.",
    "tnorm": "A t-norm models fuzzy conjunction; examples include min and algebraic product.",
    "snorm": "An s-norm models fuzzy disjunction; examples include max and algebraic sum.",
    "mamdani": (
        "Mamdani inference typically clips/scales consequent membership by antecedent activation and aggregates outputs."
    ),
    "defuzzification": (
        "Defuzzification converts fuzzy output sets to a crisp number, often via centroid or weighted average."
    ),
    "fuzzy_relation": (
        "Fuzzy relation composition (max-min) computes R o S with (R o S)_ij = max_k min(R_ik, S_kj)."
    ),
    "similarity": "Fuzzy set similarity can be measured by Jaccard index: sum min(Ai,Bi) / sum max(Ai,Bi).",
    "alpha_cut": "Alpha-cut keeps elements with membership >= alpha.",
    "fuzzy_entropy": "Fuzzy entropy quantifies ambiguity; one form is average of binary entropy of memberships.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["fuzzy_logic", "membership_function"],
    "triangular_membership": ["triangular_membership", "membership_function"],
    "trapezoidal_membership": ["trapezoidal_membership", "membership_function"],
    "gaussian_membership": ["gaussian_membership", "membership_function"],
    "fuzzy_and": ["fuzzy_and", "tnorm"],
    "fuzzy_or": ["fuzzy_or", "snorm"],
    "fuzzy_not": ["fuzzy_not"],
    "algebraic_product": ["tnorm"],
    "algebraic_sum": ["snorm"],
    "mamdani_rule": ["mamdani", "fuzzy_and"],
    "centroid_defuzzification": ["defuzzification"],
    "weighted_average_defuzzification": ["defuzzification"],
    "max_min_composition": ["fuzzy_relation"],
    "jaccard_similarity": ["similarity"],
    "alpha_cut": ["alpha_cut"],
    "fuzzy_entropy": ["fuzzy_entropy"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "fuzzy_logic"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

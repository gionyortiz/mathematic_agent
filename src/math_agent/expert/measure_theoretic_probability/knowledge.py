"""Knowledge base for measure-theoretic probability expert module."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "measure_theoretic_probability": "Measure-theoretic probability formalizes probability as a measure on a sigma-algebra over a sample space.",
    "probability_space": "A probability space is (Omega, F, P) where F is a sigma-algebra on Omega and P is a probability measure.",
    "sigma_algebra_membership": "A sigma-algebra is closed under complements and countable unions, and contains the empty set.",
    "event_probability": "Probability of an event A is P(A), with 0 <= P(A) <= 1.",
    "complement_probability": "Complement rule: P(A^c) = 1 - P(A).",
    "union_probability": "Union rule: P(A ∪ B) = P(A) + P(B) - P(A ∩ B).",
    "conditional_probability": "Conditional probability: P(A|B) = P(A ∩ B) / P(B), if P(B) > 0.",
    "independence_check": "Events A and B are independent iff P(A ∩ B) = P(A)P(B).",
    "bayes_theorem": "Bayes theorem: P(A|B) = P(B|A)P(A) / P(B), when P(B) > 0.",
    "law_total_probability": "Law of total probability: if {B_i} partitions Omega, then P(A)=sum_i P(A|B_i)P(B_i).",
    "expectation_discrete": "For discrete X, E[X] = sum_x x p(x).",
    "variance_discrete": "Var(X)=E[X^2] - (E[X])^2.",
    "indicator_expectation": "E[1_A] = P(A).",
    "linearity_expectation": "Linearity: E[aX+bY+c]=aE[X]+bE[Y]+c.",
    "markov_inequality": "Markov: for nonnegative X and a>0, P(X >= a) <= E[X]/a.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["measure_theoretic_probability"],
    "probability_space": ["probability_space"],
    "sigma_algebra_membership": ["sigma_algebra_membership"],
    "event_probability": ["event_probability"],
    "complement_probability": ["complement_probability"],
    "union_probability": ["union_probability"],
    "conditional_probability": ["conditional_probability"],
    "independence_check": ["independence_check"],
    "bayes_theorem": ["bayes_theorem"],
    "law_total_probability": ["law_total_probability"],
    "expectation_discrete": ["expectation_discrete"],
    "variance_discrete": ["variance_discrete", "expectation_discrete"],
    "indicator_expectation": ["indicator_expectation"],
    "linearity_expectation": ["linearity_expectation"],
    "markov_inequality": ["markov_inequality"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "measure_theoretic_probability"])
    return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

"""Knowledge base for the Conditional Probability Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "conditional_probability": (
        "Conditional probability measures the probability of event A occurring given that event B has occurred: "
        "P(A|B)=P(A∩B)/P(B), where P(B)>0."
    ),
    "intersection_from_conditional": (
        "The intersection can be recovered from conditional probability using P(A∩B)=P(A|B)P(B)."
    ),
    "reverse_conditional": (
        "Reverse conditional probability uses Bayes-style rearrangement: P(B|A)=P(A|B)P(B)/P(A)."
    ),
    "bayes_theorem": (
        "Bayes theorem updates probability using P(A|B)=P(B|A)P(A)/P(B)."
    ),
    "law_total_probability": (
        "The law of total probability computes an event probability by conditioning on a partition."
    ),
    "independence": (
        "Events A and B are independent if P(A|B)=P(A), equivalently P(A∩B)=P(A)P(B)."
    ),
    "multiplication_rule": (
        "The multiplication rule states P(A∩B)=P(A)P(B|A)=P(B)P(A|B)."
    ),
    "union_probability": (
        "Union probability follows P(A∪B)=P(A)+P(B)-P(A∩B)."
    ),
    "complement_probability": (
        "The complement rule states P(not A)=1-P(A)."
    ),
    "contingency_table": (
        "A contingency table organizes counts for event intersections and margins, making conditional probabilities count ratios."
    ),
    "diagnostic_probability": (
        "Diagnostic probability uses prevalence, sensitivity, and false-positive rate to compute posterior probability after a test result."
    ),
    "odds": (
        "Odds convert probability p into p/(1-p), and convert back by odds/(1+odds)."
    ),
    "probability_tree": (
        "A probability tree multiplies probabilities along branches to compute path probabilities."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["conditional_probability", "multiplication_rule", "independence"],
    "conditional_probability": ["conditional_probability"],
    "intersection_from_conditional": ["intersection_from_conditional", "multiplication_rule"],
    "reverse_conditional": ["reverse_conditional", "bayes_theorem"],
    "bayes_theorem": ["bayes_theorem", "conditional_probability"],
    "law_total_probability_binary": ["law_total_probability"],
    "independence_check": ["independence"],
    "multiplication_rule": ["multiplication_rule"],
    "union_from_conditional": ["union_probability", "intersection_from_conditional"],
    "complement_probability": ["complement_probability"],
    "contingency_table_conditional": ["contingency_table", "conditional_probability"],
    "diagnostic_positive_posterior": ["diagnostic_probability", "bayes_theorem", "law_total_probability"],
    "odds_from_probability": ["odds"],
    "probability_from_odds": ["odds"],
    "probability_tree_branch": ["probability_tree", "multiplication_rule"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "conditional_probability"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

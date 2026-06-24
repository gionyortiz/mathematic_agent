"""Knowledge base for the Logistic Regression Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "logistic_regression": (
        "Logistic regression models class probability with p=1/(1+exp(-z)), where z=w·x+b, "
        "and uses log-loss for optimization."
    ),
    "sigmoid": "Sigmoid maps real-valued scores to (0,1): sigma(z)=1/(1+exp(-z)).",
    "logit": "Logit is inverse-sigmoid: logit(p)=ln(p/(1-p)) for p in (0,1).",
    "cross_entropy": "Binary cross entropy is -[y ln p + (1-y) ln(1-p)].",
    "gradient": "For one sample, dz=(p-y), grad_w=dz*x, grad_b=dz.",
    "decision_boundary": "Binary decision boundary is w·x+b=0.",
    "metrics": "Precision, recall, F1, and accuracy summarize classification outcomes.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["logistic_regression"],
    "sigmoid": ["sigmoid"],
    "logit": ["logit"],
    "probability": ["logistic_regression", "sigmoid"],
    "predict": ["logistic_regression", "decision_boundary"],
    "binary_cross_entropy": ["cross_entropy"],
    "gradient_sample": ["gradient", "sigmoid"],
    "update_step": ["gradient"],
    "odds_from_probability": ["logit"],
    "probability_from_odds": ["logit"],
    "decision_boundary_x2": ["decision_boundary"],
    "classification_metrics": ["metrics"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "logistic_regression"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

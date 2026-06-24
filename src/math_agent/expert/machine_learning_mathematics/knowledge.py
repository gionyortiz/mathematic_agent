"""Knowledge base for the Machine Learning Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "machine_learning_mathematics": "Machine learning mathematics connects optimization, probability, and linear algebra to train predictive models.",
    "gradient_descent_step": "Gradient descent update: w_new = w - alpha * grad.",
    "sigmoid_derivative": "Sigmoid derivative: sigma'(z) = sigma(z) * (1 - sigma(z)).",
    "softmax": "Softmax maps logits to a probability simplex via exponentials and normalization.",
    "binary_cross_entropy": "Binary cross entropy: -[y ln p + (1-y) ln(1-p)], with clipping near 0 and 1.",
    "f1_score": "F1 score is the harmonic mean of precision and recall.",
    "entropy": "Shannon entropy: H(p) = -sum_i p_i ln p_i for normalized probabilities.",
    "kl_divergence": "KL divergence: D_KL(P||Q) = sum_i p_i ln(p_i/q_i), asymmetric and nonnegative.",
    "gini_index": "Gini impurity: 1 - sum_i p_i^2.",
    "information_gain": "Information gain: H(parent) - weighted child entropy.",
    "r_squared": "Coefficient of determination: R^2 = 1 - SS_res/SS_tot.",
    "l2_regularization": "L2 regularization term commonly written as (lambda/2) * ||w||^2.",
    "momentum_update": "Momentum update for velocity: v_new = beta * v - lr * grad.",
    "adam_first_moment": "Adam first moment estimate: m_new = beta1 * m + (1-beta1) * g.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["machine_learning_mathematics"],
    "gradient_descent_step": ["gradient_descent_step"],
    "sigmoid_derivative": ["sigmoid_derivative"],
    "softmax": ["softmax"],
    "binary_cross_entropy": ["binary_cross_entropy"],
    "f1_score": ["f1_score"],
    "entropy": ["entropy"],
    "kl_divergence": ["kl_divergence"],
    "gini_index": ["gini_index"],
    "information_gain": ["information_gain"],
    "r_squared": ["r_squared"],
    "l2_regularization": ["l2_regularization"],
    "momentum_update": ["momentum_update"],
    "adam_first_moment": ["adam_first_moment"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "machine_learning_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

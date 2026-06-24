"""Knowledge base for the Loss Functions Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "loss_functions": "Loss functions measure prediction error and guide optimization by gradients.",
    "mse": "Mean squared error is mean((y_hat - y)^2).",
    "mae": "Mean absolute error is mean(|y_hat - y|).",
    "huber": "Huber loss is quadratic near zero and linear outside delta.",
    "binary_cross_entropy": "Binary cross entropy: -[y ln p + (1-y) ln(1-p)].",
    "categorical_cross_entropy": "Categorical cross entropy: -sum_i y_i ln p_i.",
    "hinge": "Hinge loss for labels in {-1,1}: max(0, 1 - y*s).",
    "squared_hinge": "Squared hinge loss: max(0, 1 - y*s)^2.",
    "log_cosh": "Log-cosh loss is ln(cosh(y_hat-y)); smooth and near-quadratic around zero.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["loss_functions"],
    "mse": ["mse"],
    "mae": ["mae"],
    "huber": ["huber"],
    "binary_cross_entropy": ["binary_cross_entropy"],
    "categorical_cross_entropy": ["categorical_cross_entropy"],
    "hinge": ["hinge"],
    "squared_hinge": ["squared_hinge"],
    "log_cosh": ["log_cosh"],
    "rmse": ["mse"],
    "residuals": ["loss_functions"],
    "l2_regularized_objective": ["mse"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "loss_functions"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

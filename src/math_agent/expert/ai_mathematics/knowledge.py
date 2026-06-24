"""Knowledge base for the AI Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "ai_mathematics": (
        "AI mathematics studies the numerical and statistical foundations of machine learning, "
        "including optimization, loss functions, gradients, activations, probability, entropy, "
        "linear algebra, and model evaluation."
    ),
    "gradient_descent": (
        "Gradient descent updates parameters by moving opposite the gradient of the loss: "
        "w_new = w - alpha * gradient."
    ),
    "learning_rate": (
        "The learning rate controls the step size in optimization. Too large can diverge; "
        "too small can learn slowly."
    ),
    "loss_function": "A loss function measures prediction error. Training tries to minimize this value.",
    "mean_squared_error": (
        "Mean squared error is the average squared difference between actual and predicted values."
    ),
    "mean_absolute_error": (
        "Mean absolute error is the average absolute difference between actual and predicted values."
    ),
    "binary_cross_entropy": "Binary cross entropy measures error for binary probabilistic classification.",
    "categorical_cross_entropy": (
        "Categorical cross entropy measures error between a true class distribution and predicted probabilities."
    ),
    "entropy": "Entropy measures uncertainty in a probability distribution: H = -Σ p log p.",
    "kl_divergence": "KL divergence measures how one probability distribution differs from another: D_KL(P||Q).",
    "sigmoid": "Sigmoid maps a scalar logit to a probability-like value between 0 and 1.",
    "softmax": "Softmax converts logits into a probability distribution over classes.",
    "relu": "ReLU activation is max(0, x), commonly used in neural networks.",
    "tanh": "Tanh maps inputs to values between -1 and 1.",
    "dot_product": "Dot product combines two vectors by summing elementwise products.",
    "vector_norm": "The L2 norm measures vector magnitude: ||x|| = sqrt(Σx_i²).",
    "cosine_similarity": "Cosine similarity measures the angle-based similarity between two nonzero vectors.",
    "linear_prediction": "A linear model computes prediction y = w·x + b.",
    "logistic_probability": "Logistic regression computes probability by applying sigmoid to a linear logit.",
    "classification_metrics": "Classification metrics include accuracy, precision, recall, specificity, and F1 score.",
    "backpropagation": "Backpropagation applies the chain rule to compute gradients through neural network layers.",
}

RELATED: dict[str, list[str]] = {
    "gradient_descent_update": ["gradient_descent", "learning_rate", "loss_function"],
    "mean_squared_error": ["mean_squared_error", "loss_function"],
    "mean_absolute_error": ["mean_absolute_error", "loss_function"],
    "binary_cross_entropy": ["binary_cross_entropy", "loss_function", "sigmoid"],
    "categorical_cross_entropy": ["categorical_cross_entropy", "loss_function", "softmax"],
    "entropy": ["entropy"],
    "kl_divergence": ["kl_divergence", "entropy"],
    "softmax": ["softmax"],
    "sigmoid": ["sigmoid"],
    "relu": ["relu"],
    "tanh": ["tanh"],
    "dot_product": ["dot_product"],
    "vector_norm": ["vector_norm"],
    "cosine_similarity": ["cosine_similarity", "dot_product", "vector_norm"],
    "linear_prediction": ["linear_prediction", "dot_product"],
    "logistic_probability": ["logistic_probability", "sigmoid", "linear_prediction"],
    "classification_metrics": ["classification_metrics"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "ai_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

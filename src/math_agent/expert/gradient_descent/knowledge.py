"""Knowledge base for Gradient Descent Expert"""

KNOWLEDGE = {
    "batch_gradient_descent": "Update using full dataset gradient: θ_{t+1} = θ_t - α∇L(θ_t)",
    "stochastic_gradient_descent": "Update using single sample gradient: θ_{t+1} = θ_t - α∇L(θ_t, x_i)",
    "mini_batch_gradient_descent": "Update using subset of samples: θ_{t+1} = θ_t - α∇L(θ_t, B_i)",
    "learning_rate": "Step size α controlling update magnitude; affects convergence speed and stability",
    "gradient": "Vector of partial derivatives ∇L = (∂L/∂θ_1, ..., ∂L/∂θ_n); direction of steepest ascent",
    "convergence": "When ||∇L(θ_t)|| < ε or loss change < δ over iterations",
    "loss_function": "Objective L(θ) to minimize; measures prediction error",
    "momentum": "Accumulate velocity v_t = βv_{t-1} + ∇L; accelerates convergence",
    "velocity": "Accumulated gradient direction v_t; represents momentum term",
    "adam_optimizer": "Adaptive moment: m_t = β₁m_{t-1} + (1-β₁)∇L; v_t = β₂v_{t-1} + (1-β₂)(∇L)²",
    "rmsprop_optimizer": "Adaptive learning rate: v_t = βv_{t-1} + (1-β)g_t²; θ ← θ - α·g_t/√(v_t + ε)",
    "adagrad_optimizer": "Sum of squared gradients: h_t = h_{t-1} + g_t²; θ ← θ - α·g_t/√(h_t + ε)",
    "step_size_decay": "Decay learning rate: α_t = α_0/(1 + λt) or α_t = α_0·exp(-λt)",
    "parameter_update": "θ ← θ + Δθ where Δθ is the computed step",
    "backpropagation": "Chain rule application to compute gradients through neural network layers",
    "gradient_norm": "||∇L|| = √(Σ(∂L/∂θ_i)²); measure of gradient magnitude",
    "effective_learning_rate": "Adjusted learning rate after decay or adaptive schemes",
    "batch_size": "Number of samples in each mini-batch; affects gradient noise",
    "epoch": "One complete pass through entire training dataset",
}

RELATED = {
    "batch update": "batch_gradient_descent",
    "stochastic update": "stochastic_gradient_descent",
    "mini-batch update": "mini_batch_gradient_descent",
    "learning rate": "learning_rate",
    "step size": "learning_rate",
    "gradient": "gradient",
    "convergence criterion": "convergence",
    "loss": "loss_function",
    "objective function": "loss_function",
    "momentum": "momentum",
    "velocity term": "velocity",
    "adam": "adam_optimizer",
    "adaptive moment estimation": "adam_optimizer",
    "rmsprop": "rmsprop_optimizer",
    "adagrad": "adagrad_optimizer",
    "adaptive learning": "adagrad_optimizer",
    "decay": "step_size_decay",
    "learning rate decay": "step_size_decay",
    "exponential decay": "step_size_decay",
    "parameter": "parameter_update",
    "theta update": "parameter_update",
    "update rule": "parameter_update",
    "backprop": "backpropagation",
    "chain rule": "backpropagation",
    "gradient norm": "gradient_norm",
    "magnitude": "gradient_norm",
    "effective learning rate": "effective_learning_rate",
    "adjusted learning rate": "effective_learning_rate",
    "batch size": "batch_size",
    "epoch": "epoch",
}


def notes_for(kind: str) -> str:
    """Return explanation for a gradient descent concept."""
    notes = {
        "batch_gradient_descent": (
            "Uses all training data to compute gradient. "
            "Pros: accurate gradient, stable. Cons: slow, memory-intensive."
        ),
        "stochastic_gradient_descent": (
            "Updates with single sample. "
            "Pros: fast, memory-efficient, escapes local minima. Cons: noisy, unstable."
        ),
        "mini_batch_gradient_descent": (
            "Balance between batch and stochastic: uses subset of data. "
            "Pros: faster than batch, more stable than SGD."
        ),
        "learning_rate": (
            "Critical hyperparameter. Too high: divergence. Too low: slow convergence. "
            "Often tuned via learning rate schedules."
        ),
        "convergence": (
            "Achieved when gradients vanish or loss stabilizes. "
            "Check: gradient norm < threshold, or loss delta < threshold."
        ),
        "momentum": (
            "Accelerates convergence by accumulating past gradients. "
            "Typical β = 0.9. Helps navigate plateaus."
        ),
        "adam_optimizer": (
            "Combines momentum and adaptive learning rates. "
            "Typically β₁ = 0.9, β₂ = 0.999. Robust default choice."
        ),
        "rmsprop_optimizer": (
            "Adapts learning rate per parameter using gradient history. "
            "Good for non-stationary problems."
        ),
        "step_size_decay": (
            "Reduces learning rate over time. Common schedules: "
            "linear decay α_t = α_0(1-t/T), exponential, or step-based."
        ),
    }
    return notes.get(kind, f"See knowledge base for {kind}")

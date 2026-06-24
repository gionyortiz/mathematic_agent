"""Knowledge base for the Backpropagation Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "backpropagation_mathematics": (
        "Backpropagation mathematics computes gradients through neural-network computations "
        "using the chain rule. It supports training by showing how each parameter affects loss."
    ),
    "chain_rule": (
        "The chain rule states that if y=f(u) and u=g(x), then dy/dx=(dy/du)(du/dx). "
        "Backpropagation repeatedly applies this rule through computational graphs."
    ),
    "computational_graph": (
        "A computational graph represents calculations as nodes and edges so gradients can be "
        "propagated backward from loss to parameters."
    ),
    "gradient_descent": (
        "Gradient descent updates parameters by w_new = w - learning_rate * gradient."
    ),
    "sigmoid_derivative": (
        "If sigma(x)=1/(1+e^-x), then sigma'(x)=sigma(x)(1-sigma(x))."
    ),
    "tanh_derivative": (
        "The derivative of tanh(x) is 1 - tanh^2(x)."
    ),
    "relu_derivative": (
        "The derivative of ReLU(x)=max(0,x) is 1 for x>0 and 0 for x<0. At x=0 it is undefined or chosen by convention."
    ),
    "linear_neuron": (
        "A linear neuron computes z=w·x+b. Its gradients are dz/dw=x, dz/dx=w, and dz/db=1."
    ),
    "mse_gradient": (
        "For L=(yhat-y)^2, the gradient with respect to prediction is dL/dyhat=2(yhat-y)."
    ),
    "cross_entropy_gradient": (
        "Binary cross entropy gradient with respect to probability is (p-y)/(p(1-p))."
    ),
    "softmax_cross_entropy": (
        "For softmax followed by cross entropy, the gradient with respect to logits simplifies to softmax(logits)-target."
    ),
    "vanishing_gradient": (
        "Vanishing gradients occur when repeated multiplication by small derivatives causes early-layer gradients to become tiny."
    ),
    "exploding_gradient": (
        "Exploding gradients occur when repeated multiplication by large derivatives causes gradients to grow uncontrollably."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["backpropagation_mathematics", "chain_rule", "computational_graph"],
    "chain_rule_scalar": ["chain_rule"],
    "sigmoid_derivative": ["sigmoid_derivative", "chain_rule"],
    "tanh_derivative": ["tanh_derivative", "chain_rule"],
    "relu_derivative": ["relu_derivative"],
    "linear_neuron_forward": ["linear_neuron"],
    "linear_neuron_gradients": ["linear_neuron", "chain_rule"],
    "mse_gradient": ["mse_gradient"],
    "binary_cross_entropy_gradient": ["cross_entropy_gradient"],
    "softmax_cross_entropy_gradient": ["softmax_cross_entropy"],
    "gradient_descent_update": ["gradient_descent"],
    "one_neuron_mse_update": ["linear_neuron", "mse_gradient", "gradient_descent"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "backpropagation_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

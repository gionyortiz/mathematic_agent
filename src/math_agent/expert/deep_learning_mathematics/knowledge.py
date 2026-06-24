"""Knowledge base for the Deep Learning Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "deep_learning_mathematics": (
        "Deep learning mathematics studies neural-network computation using tensors, linear algebra, "
        "calculus, optimization, probability, loss functions, gradients, and backpropagation."
    ),
    "neural_network": (
        "A neural network is a composition of parameterized layers and nonlinear activations trained to approximate functions."
    ),
    "tensor": (
        "A tensor is a multidimensional array used to represent batches, features, weights, activations, and gradients."
    ),
    "dense_layer": (
        "A dense layer computes y=xW+b and has input_size*output_size weights plus optional biases."
    ),
    "matrix_multiplication": (
        "Matrix multiplication shape rule: (m,n) times (n,p) produces (m,p)."
    ),
    "activation_function": (
        "An activation function introduces nonlinearity into a neural network."
    ),
    "sigmoid": (
        "The sigmoid activation is sigma(x)=1/(1+e^-x), with derivative sigma(x)(1-sigma(x))."
    ),
    "tanh": (
        "The tanh activation maps inputs to (-1,1), with derivative 1-tanh^2(x)."
    ),
    "relu": (
        "ReLU is max(0,x), commonly used because it is simple and helps reduce vanishing gradients for positive activations."
    ),
    "softmax": (
        "Softmax converts logits into a probability distribution by exponentiating and normalizing."
    ),
    "loss_function": (
        "A loss function measures prediction error and defines the objective optimized during training."
    ),
    "cross_entropy": (
        "Cross-entropy penalizes assigning low probability to the true class."
    ),
    "binary_cross_entropy": (
        "Binary cross entropy is -[y log(p)+(1-y)log(1-p)]."
    ),
    "mean_squared_error": (
        "Mean squared error averages squared differences between predictions and targets."
    ),
    "backpropagation": (
        "Backpropagation applies the chain rule backward through a computational graph to compute gradients."
    ),
    "gradient_descent": (
        "Gradient descent updates parameters by moving opposite the gradient: w_new=w-lr*gradient."
    ),
    "adam_optimizer": (
        "Adam uses exponential moving averages of gradients and squared gradients with bias correction."
    ),
    "convolution": (
        "Convolution layers apply learned kernels over spatial dimensions. Output size is floor((input+2p-k)/s)+1."
    ),
    "pooling": (
        "Pooling reduces spatial resolution by summarizing local windows."
    ),
    "attention": (
        "Scaled dot-product attention uses scores QK^T/sqrt(d_k) before softmax weighting."
    ),
    "dropout": (
        "Dropout randomly disables activations during training. Inverted dropout scales active units by 1/keep_prob."
    ),
    "batch_normalization": (
        "Batch normalization normalizes activations using batch mean and variance, then applies learned scale and shift."
    ),
    "layer_normalization": (
        "Layer normalization normalizes features within each sample, then applies scale and shift."
    ),
    "learning_rate_decay": (
        "Learning-rate decay reduces the step size over training steps or epochs."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["deep_learning_mathematics", "neural_network", "backpropagation"],
    "dense_parameter_count": ["dense_layer", "tensor"],
    "matmul_shape": ["matrix_multiplication", "tensor"],
    "sigmoid": ["sigmoid", "activation_function"],
    "tanh": ["tanh", "activation_function"],
    "relu": ["relu", "activation_function"],
    "leaky_relu": ["relu", "activation_function"],
    "softmax": ["softmax"],
    "categorical_cross_entropy": ["cross_entropy", "loss_function"],
    "binary_cross_entropy": ["binary_cross_entropy", "loss_function"],
    "mean_squared_error": ["mean_squared_error", "loss_function"],
    "gradient_descent_update": ["gradient_descent", "backpropagation"],
    "adam_step": ["adam_optimizer", "gradient_descent"],
    "conv_output_size": ["convolution"],
    "conv2d_parameter_count": ["convolution", "tensor"],
    "pool_output_size": ["pooling"],
    "attention_scale": ["attention"],
    "dropout_inverted_train": ["dropout"],
    "learning_rate_decay": ["learning_rate_decay", "gradient_descent"],
    "batch_norm_scalar": ["batch_normalization"],
    "layer_norm_vector": ["layer_normalization"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "deep_learning_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

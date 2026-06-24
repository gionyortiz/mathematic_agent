"""Knowledge base for the Distribution Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "distribution_theory": (
        "Distribution theory studies generalized functions as continuous linear functionals "
        "on spaces of test functions. It allows objects like Dirac delta to be differentiated "
        "and transformed rigorously."
    ),
    "generalized_function": (
        "A generalized function is an object that acts on test functions rather than being evaluated pointwise."
    ),
    "test_function": (
        "A test function is typically a smooth compactly supported function used as an input to a distribution."
    ),
    "regular_distribution": (
        "A locally integrable function f defines a regular distribution by T_f(phi)=integral f(x)phi(x)dx."
    ),
    "singular_distribution": (
        "A singular distribution is not represented by an ordinary locally integrable function, such as Dirac delta."
    ),
    "dirac_delta": (
        "The Dirac delta distribution delta_a acts on test functions by delta_a(phi)=phi(a)."
    ),
    "delta_derivative": (
        "The derivative of the shifted delta satisfies delta_a^(n)(phi)=(-1)^n phi^(n)(a)."
    ),
    "heaviside_distribution": (
        "The Heaviside function H has distributional derivative D(H)=delta."
    ),
    "distributional_derivative": (
        "The distributional derivative is defined by <T', phi> = -<T, phi'>."
    ),
    "weak_derivative": (
        "A weak derivative generalizes classical differentiation using integration against test functions."
    ),
    "convolution_with_delta": (
        "Convolution with a shifted delta translates a function or distribution: f*delta_a=f(x-a)."
    ),
    "singular_support": (
        "The singular support of a distribution is the set where it fails to be represented by a smooth function."
    ),
    "tempered_distribution": (
        "A tempered distribution acts on Schwartz test functions and supports Fourier transform theory."
    ),
    "schwartz_distribution": (
        "A Schwartz distribution is a continuous linear functional on compactly supported smooth test functions."
    ),
    "fourier_transform_distributions": (
        "Fourier transforms extend to tempered distributions by duality."
    ),
    "principal_value": (
        "The Cauchy principal value distribution PV(1/x) assigns meaning to the singular function 1/x "
        "by symmetric limiting integration around zero."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["distribution_theory", "test_function", "dirac_delta"],
    "dirac_action": ["dirac_delta", "test_function"],
    "shifted_delta_action": ["dirac_delta"],
    "scaled_delta_action": ["dirac_delta"],
    "delta_derivative_action": ["delta_derivative", "distributional_derivative"],
    "heaviside_derivative": ["heaviside_distribution", "dirac_delta"],
    "regular_distribution_action": ["regular_distribution", "test_function"],
    "weak_derivative_smooth_function": ["weak_derivative"],
    "distribution_derivative_regular": ["distributional_derivative", "regular_distribution"],
    "convolution_delta_shifts": ["convolution_with_delta", "dirac_delta"],
    "convolution_function_delta": ["convolution_with_delta"],
    "singular_support_delta": ["singular_support", "dirac_delta"],
    "singular_support_smooth": ["singular_support", "regular_distribution"],
    "fourier_delta_shift": ["fourier_transform_distributions", "dirac_delta"],
    "fourier_derivative_rule": ["fourier_transform_distributions", "distributional_derivative"],
    "principal_value_definition": ["principal_value"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "distribution_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

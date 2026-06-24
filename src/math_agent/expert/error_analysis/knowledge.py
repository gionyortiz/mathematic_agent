"""Knowledge base for the Error Analysis Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "error_analysis": (
        "Error analysis studies the size, source, propagation, and control of errors in measurements, "
        "approximations, simulations, and numerical algorithms."
    ),
    "absolute_error": "Absolute error is |measured - true|.",
    "signed_error": (
        "Signed error is measured - true, preserving whether the approximation is above or below the reference."
    ),
    "relative_error": "Relative error is |measured - true| / |true|.",
    "percent_error": "Percent error is relative error multiplied by 100.",
    "mean_absolute_error": "MAE is the average of absolute residuals.",
    "mean_squared_error": "MSE is the average of squared residuals.",
    "root_mean_squared_error": "RMSE is the square root of MSE.",
    "maximum_absolute_error": "Maximum absolute error is the largest absolute residual.",
    "tolerance": (
        "A value is within tolerance if its absolute deviation from the target is no larger than the tolerance."
    ),
    "rounding_error": "Nearest-unit rounding has absolute error at most half the rounding unit.",
    "truncation_error": (
        "Truncation error comes from replacing an infinite or exact process with a finite approximation."
    ),
    "numerical_stability": (
        "Numerical stability describes whether small perturbations, roundoff, or local discretization errors stay controlled instead of growing catastrophically."
    ),
    "measurement_reliability": (
        "Measurement reliability is the consistency and repeatability of measured values under repeated trials or equivalent conditions."
    ),
    "error_propagation": "Error propagation estimates how uncertainty in inputs affects uncertainty in outputs.",
    "residuals": "A residual is actual minus predicted.",
    "condition_number": (
        "A condition number estimates how much relative input error can be amplified in the output."
    ),
    "convergence_error": (
        "Convergence error tracks how approximation error decreases as resolution or iteration improves."
    ),
    "significant_figures": "Significant figures estimate how many leading digits of an approximation are reliable.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["error_analysis", "absolute_error", "relative_error"],
    "absolute_error": ["absolute_error"],
    "signed_error": ["signed_error"],
    "relative_error": ["relative_error"],
    "percent_error": ["percent_error"],
    "mean_absolute_error": ["mean_absolute_error", "residuals"],
    "mean_squared_error": ["mean_squared_error", "residuals"],
    "root_mean_squared_error": ["root_mean_squared_error", "mean_squared_error"],
    "max_absolute_error": ["maximum_absolute_error"],
    "tolerance_check": ["tolerance", "absolute_error"],
    "rounding_error_bound": ["rounding_error"],
    "truncation_error_concept": ["truncation_error"],
    "measurement_reliability_metrics": ["measurement_reliability", "error_analysis"],
    "significant_figures_estimate": ["significant_figures", "relative_error"],
    "propagate_sum_errors": ["error_propagation"],
    "propagate_product_relative_errors": ["error_propagation", "relative_error"],
    "propagate_power_relative_error": ["error_propagation", "relative_error"],
    "residuals": ["residuals"],
    "condition_amplification": ["condition_number", "relative_error"],
    "convergence_order": ["convergence_error"],
    "absolute_error_interval": ["absolute_error"],
    "relative_error_interval": ["relative_error", "absolute_error"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "error_analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
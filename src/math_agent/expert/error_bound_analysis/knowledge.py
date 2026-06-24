"""Knowledge base for the Error Bound Analysis Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "error_bound_analysis": (
        "Error bound analysis studies guaranteed upper limits on approximation, measurement, truncation, "
        "rounding, propagation, and numerical-method errors."
    ),
    "absolute_error_bound": "An absolute error bound B means |approximation - true value| <= B.",
    "relative_error_bound": "A relative error bound r means |approximation - true|/|true| <= r.",
    "interval_bound": "An interval bound [L,U] guarantees the true value lies in that interval.",
    "tolerance_bound": "A tolerance guarantee holds when proven error bound <= tolerance.",
    "triangle_inequality": "Triangle inequality gives ||a+b|| <= ||a|| + ||b||.",
    "sum_error_bound": "Worst-case sum/difference error bound is the sum of absolute component bounds.",
    "product_error_bound": (
        "For products, relative errors add approximately; rigorous multiplicative bounds can be tighter and safer."
    ),
    "quotient_error_bound": (
        "For quotients, denominator uncertainty can amplify error; require denominator relative error < 1."
    ),
    "power_error_bound": "For y=x^n, relative error is approximately |n| times relative error in x.",
    "condition_number_bound": "Condition number bounds output relative error by kappa times input relative error.",
    "contraction_bound": (
        "Contraction mappings (Lipschitz < 1) provide fixed-point existence and computable a priori/a posteriori bounds."
    ),
    "geometric_tail_bound": "A geometric tail with first omitted term a and ratio r has bound a/(1-r) for 0<=r<1.",
    "alternating_series_bound": "Alternating-series remainder is bounded by the next omitted term.",
    "taylor_remainder_bound": "Lagrange remainder bound: M|x-a|^(n+1)/(n+1)!.",
    "trapezoidal_rule_bound": "Composite trapezoidal error bound: M2(b-a)^3/(12n^2).",
    "simpson_rule_bound": "Composite Simpson error bound: M4(b-a)^5/(180n^4), with even n.",
    "bisection_error_bound": "After n bisection steps, interval length bound is L/2^n.",
    "newton_residual_bound": "If |f'|>=m near root, then distance-to-root <= |f(x)|/m.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["error_bound_analysis", "absolute_error_bound", "relative_error_bound"],
    "absolute_error_bound_from_true": ["absolute_error_bound"],
    "absolute_interval": ["interval_bound", "absolute_error_bound"],
    "relative_error_bound": ["relative_error_bound"],
    "relative_interval": ["interval_bound", "relative_error_bound"],
    "percent_bound": ["relative_error_bound"],
    "tolerance_bound_check": ["tolerance_bound", "absolute_error_bound"],
    "triangle_inequality_bound": ["triangle_inequality"],
    "sum_error_bound": ["sum_error_bound"],
    "difference_error_bound": ["sum_error_bound"],
    "product_relative_error_bound": ["product_error_bound", "relative_error_bound"],
    "quotient_relative_error_bound": ["quotient_error_bound", "relative_error_bound"],
    "power_relative_error_bound": ["power_error_bound", "relative_error_bound"],
    "condition_number_bound": ["condition_number_bound", "relative_error_bound"],
    "contraction_fixed_point_bound": ["contraction_bound"],
    "geometric_tail_bound": ["geometric_tail_bound"],
    "alternating_series_bound": ["alternating_series_bound"],
    "taylor_lagrange_bound": ["taylor_remainder_bound"],
    "trapezoidal_error_bound": ["trapezoidal_rule_bound"],
    "simpson_error_bound": ["simpson_rule_bound"],
    "bisection_error_bound": ["bisection_error_bound"],
    "bisection_iterations_needed": ["bisection_error_bound"],
    "newton_residual_error_bound": ["newton_residual_bound"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "error_bound_analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
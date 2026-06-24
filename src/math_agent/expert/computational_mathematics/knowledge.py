"""Knowledge base for the Computational Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "computational_mathematics": (
        "Computational mathematics studies numerical algorithms for approximating, solving, "
        "and analyzing mathematical problems using finite computational procedures."
    ),
    "numerical_methods": (
        "Numerical methods approximate mathematical quantities such as roots, integrals, derivatives, "
        "solutions of equations, and differential-equation states."
    ),
    "error_analysis": ("Error analysis studies the difference between exact values and approximations."),
    "absolute_error": ("Absolute error is |true value - approximate value|."),
    "relative_error": ("Relative error is |true-approx|/|true| when true is nonzero."),
    "floating_point_arithmetic": ("Floating-point arithmetic represents real numbers approximately with finite precision."),
    "numerical_stability": ("A numerically stable algorithm does not excessively amplify small input or rounding errors."),
    "conditioning": ("Conditioning measures how sensitive a mathematical problem is to small changes in input."),
    "bisection_method": ("Bisection finds a root in an interval where a continuous function changes sign."),
    "newton_method": ("Newton's method uses tangent-line updates x_{n+1}=x_n-f(x_n)/f'(x_n)."),
    "secant_method": (
        "The secant method approximates Newton's method using two previous points instead of an exact derivative."
    ),
    "fixed_point_iteration": ("Fixed-point iteration repeatedly applies x_{n+1}=g(x_n)."),
    "central_difference": ("Central difference approximates f'(x) by (f(x+h)-f(x-h))/(2h)."),
    "trapezoidal_rule": ("The trapezoidal rule approximates integrals using trapezoids under the curve."),
    "simpson_rule": ("Simpson's rule approximates integrals using quadratic interpolation over pairs of subintervals."),
    "euler_method": ("Euler's method approximates ODE solutions with y_{n+1}=y_n+h f(t_n,y_n)."),
    "runge_kutta_method": (
        "Runge-Kutta methods approximate ODE solutions using weighted slope evaluations; RK4 is a common fourth-order method."
    ),
    "interpolation": ("Interpolation estimates values between known data points."),
    "lagrange_interpolation": ("Lagrange interpolation constructs a polynomial passing through supplied data points."),
    "gaussian_elimination": (
        "Gaussian elimination solves linear systems by eliminating variables and back-substituting."
    ),
    "jacobi_iteration": ("Jacobi iteration solves linear systems iteratively using previous-step values."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["computational_mathematics", "numerical_methods", "numerical_stability"],
    "absolute_error": ["absolute_error", "error_analysis"],
    "relative_error": ["relative_error", "error_analysis"],
    "percent_error": ["relative_error", "error_analysis"],
    "round_value": ["floating_point_arithmetic"],
    "bisection_root": ["bisection_method"],
    "newton_root": ["newton_method"],
    "secant_root": ["secant_method"],
    "fixed_point_iteration": ["fixed_point_iteration"],
    "central_difference_derivative": ["central_difference"],
    "trapezoidal_rule": ["trapezoidal_rule"],
    "simpson_rule": ["simpson_rule"],
    "euler_ode_step": ["euler_method"],
    "rk4_ode_step": ["runge_kutta_method"],
    "linear_interpolation": ["interpolation"],
    "lagrange_interpolation": ["lagrange_interpolation", "interpolation"],
    "gaussian_solve": ["gaussian_elimination"],
    "jacobi_solve": ["jacobi_iteration"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "computational_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

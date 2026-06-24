"""Knowledge base for the Differential Equations Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "differential_equations": (
        "Differential equations relate unknown functions to their derivatives and model continuous change."
    ),
    "ordinary_differential_equation": (
        "An ordinary differential equation involves derivatives with respect to one independent variable."
    ),
    "partial_differential_equation": (
        "A partial differential equation involves partial derivatives with respect to multiple independent variables."
    ),
    "initial_value_problem": (
        "An initial value problem specifies a differential equation and initial condition such as y(t0)=y0."
    ),
    "ode_order": (
        "The order of an ODE is the highest derivative order appearing in the equation."
    ),
    "ode_degree": (
        "The degree of a polynomial ODE is the power of the highest derivative after clearing radicals and fractions."
    ),
    "linear_ode": (
        "A linear ODE has the unknown function and its derivatives appearing only to the first power and not multiplied together."
    ),
    "nonlinear_ode": (
        "A nonlinear ODE contains nonlinear functions or products/powers of the unknown function or its derivatives."
    ),
    "separable_ode": (
        "A separable ODE can be rearranged so terms involving y and terms involving t are separated."
    ),
    "linear_first_order_ode": (
        "A first-order linear ODE has form y'+p(t)y=q(t)."
    ),
    "exponential_model": (
        "The equation y'=r*y has solution y(t)=y0*e^(rt)."
    ),
    "logistic_equation": (
        "The logistic equation y'=r*y*(1-y/K) models growth with carrying capacity K."
    ),
    "euler_method": (
        "Euler's method approximates y(t+h)=y(t)+h*f(t,y)."
    ),
    "runge_kutta_method": (
        "RK4 approximates ODE solutions using a weighted average of four slope evaluations."
    ),
    "equilibrium": (
        "An equilibrium of autonomous y'=f(y) satisfies f(y*)=0."
    ),
    "stability": (
        "For scalar autonomous ODEs, an equilibrium is locally stable if f'(y*)<0 and unstable if f'(y*)>0."
    ),
    "second_order_linear_ode": (
        "A constant-coefficient second-order ODE has form a*y''+b*y'+c*y=0."
    ),
    "characteristic_equation": (
        "For a*y''+b*y'+c*y=0, substituting y=e^(rt) gives a*r^2+b*r+c=0."
    ),
    "oscillator": (
        "Oscillator equations model repeated motion, often using second-order differential equations."
    ),
    "damped_oscillator": (
        "The damped oscillator m*x''+c*x'+k*x=0 is classified by damping ratio zeta=c/(2*sqrt(mk))."
    ),
    "phase_line": (
        "A phase line analyzes scalar autonomous dynamics by signs of f(y) between equilibria."
    ),
    "trace_determinant": (
        "For 2x2 linear systems, trace and determinant help classify stability of equilibrium at the origin."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["differential_equations", "ordinary_differential_equation", "initial_value_problem"],
    "classify_ode": ["linear_ode", "nonlinear_ode", "ode_order"],
    "ode_order": ["ode_order"],
    "ode_degree": ["ode_degree"],
    "exponential_growth_solution": ["exponential_model"],
    "exponential_decay_solution": ["exponential_model"],
    "logistic_solution": ["logistic_equation"],
    "euler_step": ["euler_method", "initial_value_problem"],
    "euler_solve": ["euler_method", "initial_value_problem"],
    "rk4_step": ["runge_kutta_method", "initial_value_problem"],
    "rk4_solve": ["runge_kutta_method", "initial_value_problem"],
    "scalar_equilibria": ["equilibrium", "phase_line"],
    "scalar_equilibrium_stability": ["stability", "equilibrium"],
    "linear_first_order_solution": ["linear_first_order_ode", "exponential_model"],
    "second_order_characteristic": ["second_order_linear_ode", "characteristic_equation"],
    "second_order_roots": ["second_order_linear_ode", "characteristic_equation"],
    "damped_oscillator_classification": ["damped_oscillator", "oscillator"],
    "harmonic_oscillator_value": ["oscillator"],
    "two_by_two_trace_determinant_stability": ["trace_determinant", "stability"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "differential_equations"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

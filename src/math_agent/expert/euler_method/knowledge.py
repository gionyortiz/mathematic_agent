"""Knowledge base for the Euler Method Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "euler_method": (
        "Euler's method is a first-order numerical method for solving initial-value problems "
        "y'=f(t,y), y(t0)=y0, using tangent-line updates."
    ),
    "explicit_euler": "Explicit Euler, also called forward Euler, updates y by y_{n+1}=y_n+h*f(t_n,y_n).",
    "euler_step": "A single Euler step advances from (t_n,y_n) to (t_n+h, y_n+h*f(t_n,y_n)).",
    "euler_integration": "Euler integration repeats the one-step formula over a grid of time points.",
    "euler_table": "An Euler table records step number, time, approximate solution, and slope values.",
    "initial_value_problem": (
        "An initial-value problem gives a differential equation and starting value, such as y'=f(t,y), y(t0)=y0."
    ),
    "local_truncation_error": (
        "Euler's one-step local truncation error is O(h^2); a common bound is M*h^2/2 when |y''|<=M."
    ),
    "global_error": (
        "Euler's global error is O(h); one common bound is (hM/(2L))*(e^{LT}-1) for Lipschitz L>0 and |y''|<=M."
    ),
    "linear_test_equation": "The linear test equation y'=lambda*y has Euler update factor 1+h*lambda.",
    "stability": (
        "For explicit Euler on y'=lambda*y, absolute stability requires |1+h*lambda|<=1."
    ),
    "step_size": "Step count over an interval is often ceil(|t_end-t0|/|h|).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["euler_method", "explicit_euler"],
    "euler_one_step": ["euler_step", "explicit_euler"],
    "euler_integrate_steps": ["euler_integration", "initial_value_problem"],
    "euler_integrate_to": ["euler_integration", "initial_value_problem"],
    "euler_table": ["euler_table", "euler_integration"],
    "linear_test_equation": ["linear_test_equation", "stability"],
    "stability_check_real_lambda": ["stability", "linear_test_equation"],
    "max_stable_step_real_negative_lambda": ["stability", "step_size"],
    "local_truncation_error_bound": ["local_truncation_error"],
    "global_error_bound": ["global_error"],
    "absolute_error": ["global_error"],
    "relative_error": ["global_error"],
    "step_count": ["step_size", "euler_integration"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "euler_method"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
"""Knowledge base for the Delay Differential Equations Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "delay_differential_equations": (
        "A delay differential equation is a differential equation where the derivative at time t "
        "depends on values of the state at earlier times, such as y(t-tau)."
    ),
    "constant_delay": (
        "A constant-delay DDE uses a fixed delay tau, so delayed terms have the form y(t-tau)."
    ),
    "history_function": (
        "A history function defines the solution before the initial time, usually on an interval such as [-tau,0]."
    ),
    "method_of_steps": (
        "The method of steps solves a DDE interval by interval, treating delayed values from earlier intervals as known history."
    ),
    "retarded_dde": (
        "A retarded DDE has delayed state terms but does not contain delayed derivatives."
    ),
    "neutral_dde": (
        "A neutral DDE includes delayed derivatives, making analysis and numerical solution more delicate."
    ),
    "distributed_delay": (
        "A distributed-delay equation depends on an integral or weighted average of past states rather than one discrete delay."
    ),
    "state_dependent_delay": (
        "A state-dependent delay DDE has a delay tau that depends on the current state or time."
    ),
    "linear_dde": (
        "A scalar linear DDE often has form y'(t)=a*y(t)+b*y(t-tau)."
    ),
    "characteristic_equation": (
        "For y'(t)=a*y(t)+b*y(t-tau), substituting y=e^(lambda*t) gives lambda-a-b*e^(-lambda*tau)=0."
    ),
    "dde_stability": (
        "DDE stability often depends on characteristic roots and can change as the delay increases."
    ),
    "delayed_logistic_equation": (
        "A delayed logistic equation can model growth where feedback depends on a past population value."
    ),
    "delay_feedback": (
        "Delay feedback systems use past state values in the feedback path, which can create oscillations or instability."
    ),
    "euler_dde_method": (
        "Euler DDE integration approximates y(t+h)=y(t)+h*f(t,y(t),y(t-tau)), using history or interpolation for delayed values."
    ),
    "interpolation": (
        "Numerical DDE solvers often interpolate stored past values to estimate y(t-tau) when the delayed time is between grid points."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["delay_differential_equations", "history_function", "method_of_steps"],
    "classify_dde": ["retarded_dde", "neutral_dde", "distributed_delay", "state_dependent_delay"],
    "delay_state_time": ["constant_delay"],
    "euler_linear_dde": ["linear_dde", "euler_dde_method", "history_function"],
    "euler_feedback_dde": ["delay_feedback", "euler_dde_method"],
    "delayed_logistic_step": ["delayed_logistic_equation", "euler_dde_method"],
    "linear_dde_derivative": ["linear_dde"],
    "linear_equilibrium": ["linear_dde"],
    "linear_characteristic_equation": ["characteristic_equation", "linear_dde"],
    "linear_stability_heuristic": ["dde_stability", "characteristic_equation"],
    "constant_history_table": ["history_function"],
    "linear_interpolate_history": ["interpolation", "history_function"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "delay_differential_equations"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

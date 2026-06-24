"""Knowledge base for the Control Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "control_theory": (
        "Control theory studies how dynamic systems behave and how feedback can regulate, "
        "stabilize, track, or optimize their behavior."
    ),
    "feedback_control": (
        "Feedback control measures system output and uses that information to adjust the input."
    ),
    "open_loop_system": (
        "An open-loop system acts without using output feedback."
    ),
    "closed_loop_system": (
        "A closed-loop system uses feedback to reduce error or shape dynamics."
    ),
    "transfer_function": (
        "A transfer function represents the input-output relationship of a linear time-invariant system in the Laplace domain."
    ),
    "first_order_system": (
        "A first-order system has response shaped by one time constant tau."
    ),
    "second_order_system": (
        "A second-order system is characterized by damping ratio zeta and natural frequency omega_n."
    ),
    "time_constant": (
        "The time constant tau controls how quickly a first-order system approaches its final value."
    ),
    "damping_ratio": (
        "Damping ratio zeta describes how oscillatory or damped a second-order response is."
    ),
    "natural_frequency": (
        "Natural frequency omega_n is the undamped frequency scale of a second-order system."
    ),
    "percent_overshoot": (
        "Percent overshoot measures how far a response exceeds its final value during transient response."
    ),
    "settling_time": (
        "Settling time estimates how long a response takes to remain near its final value."
    ),
    "steady_state_error": (
        "Steady-state error is the final difference between reference input and system output."
    ),
    "pid_controller": (
        "A PID controller combines proportional, integral, and derivative actions: u=Kp e + Ki integral(e) dt + Kd de/dt."
    ),
    "proportional_control": (
        "Proportional control sets controller output proportional to current error."
    ),
    "pole_stability": (
        "For continuous-time systems, poles with negative real parts indicate asymptotic stability."
    ),
    "routh_hurwitz": (
        "The Routh-Hurwitz criterion checks polynomial stability without explicitly solving for roots."
    ),
    "controllability": (
        "A state-space system is controllable if inputs can move the state across the state space."
    ),
    "observability": (
        "A state-space system is observable if internal state can be inferred from outputs over time."
    ),
    "state_space": (
        "State-space form uses xdot=Ax+Bu and y=Cx+Du."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["control_theory", "feedback_control", "state_space"],
    "closed_loop_gain": ["closed_loop_system", "feedback_control"],
    "closed_loop_transfer_gain": ["closed_loop_system", "transfer_function"],
    "open_loop_gain": ["open_loop_system", "transfer_function"],
    "first_order_final_value": ["first_order_system"],
    "first_order_time_constant_rc": ["time_constant", "first_order_system"],
    "first_order_step_response": ["first_order_system", "time_constant"],
    "second_order_metrics": ["second_order_system", "damping_ratio", "natural_frequency"],
    "percent_overshoot": ["percent_overshoot", "damping_ratio"],
    "settling_time_2_percent": ["settling_time", "damping_ratio"],
    "rise_time_approx": ["second_order_system", "natural_frequency"],
    "steady_state_error_step_type0": ["steady_state_error"],
    "pid_output": ["pid_controller"],
    "proportional_control": ["proportional_control"],
    "pole_stability": ["pole_stability"],
    "routh_second_order": ["routh_hurwitz", "pole_stability"],
    "routh_third_order": ["routh_hurwitz", "pole_stability"],
    "controllability_2x2": ["controllability", "state_space"],
    "observability_2x2": ["observability", "state_space"],
    "state_space_dimensions": ["state_space"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "control_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

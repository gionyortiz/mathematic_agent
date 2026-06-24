"""Knowledge base for the Difference Equations Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "difference_equations": (
        "Difference equations describe discrete-time systems where future values are defined from previous values."
    ),
    "recurrence_relation": (
        "A recurrence relation defines each term of a sequence using earlier terms."
    ),
    "arithmetic_sequence": (
        "An arithmetic sequence satisfies x[n]=x[0]+n*d, where d is the constant difference."
    ),
    "geometric_sequence": (
        "A geometric sequence satisfies x[n]=x[0]*r^n, where r is the constant ratio."
    ),
    "affine_recurrence": (
        "A first-order affine recurrence has form x[n+1]=a*x[n]+b."
    ),
    "fixed_point": (
        "A fixed point satisfies x*=f(x*), so if the system reaches x*, it remains there."
    ),
    "discrete_stability": (
        "For scalar x[n+1]=a*x[n]+b, the fixed point is asymptotically stable when |a|<1."
    ),
    "linear_homogeneous_recurrence": (
        "A first-order linear homogeneous recurrence x[n+1]=a*x[n] has closed form x[n]=a^n*x[0]."
    ),
    "fibonacci_recurrence": (
        "Fibonacci satisfies F[n]=F[n-1]+F[n-2] with F[0]=0, F[1]=1."
    ),
    "second_order_recurrence": (
        "A second-order linear recurrence has form x[n]=c1*x[n-1]+c2*x[n-2]."
    ),
    "logistic_map": (
        "The logistic map x[n+1]=r*x[n]*(1-x[n]) is a classic nonlinear discrete dynamical system."
    ),
    "discrete_growth": (
        "Discrete growth uses x[n]=x0*(1+r)^n for stepwise proportional increase."
    ),
    "discrete_decay": (
        "Discrete decay uses x[n]=x0*(1-r)^n for stepwise proportional decrease."
    ),
    "equilibrium_analysis": (
        "Equilibrium analysis studies fixed points and their local stability."
    ),
    "cobweb_dynamics": (
        "Cobweb diagrams visualize iterates of one-dimensional maps against y=x and y=f(x)."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["difference_equations", "recurrence_relation"],
    "arithmetic_sequence": ["arithmetic_sequence"],
    "geometric_sequence": ["geometric_sequence"],
    "simulate_affine": ["affine_recurrence"],
    "affine_fixed_point": ["affine_recurrence", "fixed_point"],
    "affine_stability": ["affine_recurrence", "discrete_stability"],
    "affine_explicit_solution": ["affine_recurrence", "linear_homogeneous_recurrence"],
    "linear_homogeneous": ["linear_homogeneous_recurrence"],
    "discrete_growth": ["discrete_growth"],
    "discrete_decay": ["discrete_decay"],
    "fibonacci_number": ["fibonacci_recurrence"],
    "fibonacci_sequence": ["fibonacci_recurrence"],
    "second_order_recurrence": ["second_order_recurrence"],
    "logistic_map": ["logistic_map", "cobweb_dynamics"],
    "logistic_fixed_points": ["logistic_map", "fixed_point", "equilibrium_analysis"],
    "logistic_stability": ["logistic_map", "discrete_stability", "equilibrium_analysis"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "difference_equations"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

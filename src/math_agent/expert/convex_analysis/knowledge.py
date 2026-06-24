"""Knowledge base for the Convex Analysis Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "convex_analysis": (
        "Convex analysis studies convex sets, convex functions, subgradients, projections, "
        "duality, conjugates, support functions, and optimality conditions."
    ),
    "convex_set": (
        "A set C is convex if for any x,y in C and lambda in [0,1], lambda*x+(1-lambda)*y is also in C."
    ),
    "convex_function": (
        "A function f is convex if f(lambda*x+(1-lambda)*y) <= lambda*f(x)+(1-lambda)*f(y)."
    ),
    "convex_combination": (
        "A convex combination uses nonnegative weights that sum to 1."
    ),
    "jensen_inequality": (
        "For convex f, Jensen gives f(sum(lambda_i x_i)) <= sum(lambda_i f(x_i))."
    ),
    "epigraph": (
        "The epigraph of f is {(x,t) : t >= f(x)} and is convex iff f is convex."
    ),
    "subgradient": (
        "A subgradient g at x satisfies f(y) >= f(x)+g*(y-x) for all y."
    ),
    "projection": (
        "Projection onto a closed convex set finds the nearest point in that set under Euclidean distance."
    ),
    "support_function": (
        "The support function of set C is sigma_C(y)=sup_{x in C} <y,x>."
    ),
    "indicator_function": (
        "The convex indicator function is 0 inside a set and +infinity outside the set."
    ),
    "convex_conjugate": (
        "The convex conjugate is f*(y)=sup_x (x*y-f(x))."
    ),
    "strong_convexity": (
        "A function is strongly convex if it has at least quadratic curvature with parameter mu>0."
    ),
    "lipschitz_gradient": (
        "A differentiable function has Lipschitz gradient if gradient changes at most linearly with constant L."
    ),
    "optimality_condition": (
        "For unconstrained differentiable convex minimization, x is optimal iff gradient f(x)=0."
    ),
    "feasibility": (
        "A point is feasible if it satisfies all constraints of the optimization problem."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["convex_analysis", "convex_set", "convex_function"],
    "convex_combination_1d": ["convex_combination", "convex_set"],
    "is_convex_weights": ["convex_combination"],
    "jensen_two_point": ["jensen_inequality", "convex_function"],
    "quadratic_convexity": ["convex_function"],
    "quadratic_strong_convexity": ["strong_convexity"],
    "quadratic_minimizer": ["optimality_condition", "convex_function"],
    "absolute_value_subgradient": ["subgradient"],
    "projection_interval": ["projection", "convex_set"],
    "distance_interval": ["projection", "convex_set"],
    "projection_box_2d": ["projection", "convex_set"],
    "support_function_interval": ["support_function"],
    "indicator_interval": ["indicator_function"],
    "conjugate_quadratic": ["convex_conjugate"],
    "quadratic_lipschitz_gradient": ["lipschitz_gradient"],
    "first_order_optimality_check": ["optimality_condition"],
    "feasible_interval": ["feasibility"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "convex_analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

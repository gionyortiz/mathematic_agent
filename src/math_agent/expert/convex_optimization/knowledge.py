"""Knowledge base for the Convex Optimization Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "convex_optimization": (
        "Convex optimization studies minimization of convex objectives over convex feasible sets. "
        "Its key advantage is that local optima are global optima."
    ),
    "convex_minimization": (
        "A convex minimization problem has a convex objective and convex constraints."
    ),
    "convex_objective": (
        "A convex objective satisfies f(lambda*x+(1-lambda)*y) <= lambda*f(x)+(1-lambda)*f(y)."
    ),
    "feasibility": (
        "A feasible point satisfies all constraints."
    ),
    "first_order_optimality": (
        "For smooth unconstrained convex minimization, x* is optimal iff gradient f(x*)=0."
    ),
    "kkt_conditions": (
        "KKT conditions combine stationarity, primal feasibility, dual feasibility, and complementary slackness."
    ),
    "lagrangian": (
        "The Lagrangian combines objective and constraints with multipliers."
    ),
    "duality": (
        "Duality provides lower bounds for minimization and enables primal-dual optimality certificates."
    ),
    "primal_dual_gap": (
        "For minimization, primal-dual gap primal-dual is nonnegative at optimality and often converges to 0."
    ),
    "gradient_descent": (
        "Gradient descent updates x by x-alpha*gradient."
    ),
    "projected_gradient": (
        "Projected gradient applies a gradient step then projects onto a convex feasible set."
    ),
    "projection": (
        "Projection onto a convex set is the closest point in Euclidean norm."
    ),
    "proximal_operator": (
        "The proximal operator balances staying near a point while reducing a regularizer."
    ),
    "proximal_l1": (
        "The prox of lambda*|x| is soft-thresholding: sign(x)*max(|x|-lambda,0)."
    ),
    "strong_convexity": (
        "Strong convexity implies unique minimizers and faster convergence guarantees."
    ),
    "lipschitz_gradient": (
        "Lipschitz continuity of gradient with constant L controls safe step sizes for first-order methods."
    ),
    "penalty_method": (
        "Penalty methods add a term that discourages constraint violations."
    ),
    "barrier_method": (
        "Barrier methods keep iterates inside feasible sets by adding interior penalties."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["convex_optimization", "convex_minimization", "kkt_conditions"],
    "unconstrained_quadratic_minimize": ["convex_objective", "first_order_optimality"],
    "constrained_quadratic_interval": ["projection", "kkt_conditions"],
    "gradient_descent_step": ["gradient_descent", "lipschitz_gradient"],
    "projected_gradient_interval": ["projected_gradient", "projection"],
    "projection_interval": ["projection"],
    "projection_box": ["projection"],
    "prox_l1_scalar": ["proximal_operator", "proximal_l1"],
    "first_order_optimality": ["first_order_optimality"],
    "feasibility_interval": ["feasibility"],
    "primal_dual_gap": ["duality", "primal_dual_gap"],
    "relative_gap": ["duality", "primal_dual_gap"],
    "strong_convex_quadratic": ["strong_convexity"],
    "lipschitz_gradient_quadratic": ["lipschitz_gradient"],
    "safe_step_size": ["gradient_descent", "lipschitz_gradient"],
    "kkt_scalar_quadratic_interval": ["kkt_conditions", "lagrangian"],
    "quadratic_penalty_objective": ["penalty_method"],
    "log_barrier_interval": ["barrier_method"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "convex_optimization"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

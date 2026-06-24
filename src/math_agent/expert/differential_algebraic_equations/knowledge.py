"""Knowledge base for the Differential Algebraic Equations Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "differential_algebraic_equations": (
        "A differential-algebraic equation combines differential equations with algebraic constraints. "
        "A common residual form is F(t, y, y') = 0."
    ),
    "dae_index": (
        "The DAE index measures how many differentiations of algebraic constraints are needed to obtain an explicit ODE form."
    ),
    "semi_explicit_dae": (
        "A semi-explicit DAE often has form x'=f(t,x,z), 0=g(t,x,z), where x are differential variables and z are algebraic variables."
    ),
    "algebraic_constraint": (
        "An algebraic constraint is an equation without derivatives that must be satisfied by the dynamic variables."
    ),
    "consistent_initial_conditions": (
        "Consistent initial conditions satisfy both the differential residuals and the algebraic constraints at the initial time."
    ),
    "mass_matrix_form": (
        "Mass-matrix form writes a system as M(t,y)y'=f(t,y). If M is singular, the system is often a DAE."
    ),
    "residual_form": (
        "Residual form writes equations as F(t,y,y')=0, which is common in DAE solvers."
    ),
    "algebraic_jacobian": (
        "For semi-explicit index-1 DAEs, the Jacobian of algebraic constraints with respect to algebraic variables should be nonsingular."
    ),
    "index_reduction": (
        "Index reduction differentiates constraints or introduces variables to transform high-index DAEs into lower-index systems."
    ),
    "hidden_constraint": (
        "A hidden constraint is obtained by differentiating an algebraic constraint, such as velocity constraints from position constraints."
    ),
    "constrained_pendulum": (
        "A pendulum in Cartesian coordinates is a classic DAE: dynamics plus the length constraint x^2+y^2=L^2."
    ),
    "baumgarte_stabilization": (
        "Baumgarte stabilization adds damping-like correction terms to reduce drift from algebraic constraints."
    ),
    "projection_method": (
        "A projection method takes a numerical step and projects the result back onto the algebraic constraint manifold."
    ),
    "stiffness": (
        "DAEs are often stiff and commonly require implicit numerical methods."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["differential_algebraic_equations", "dae_index", "semi_explicit_dae"],
    "classify_system": ["differential_algebraic_equations"],
    "constraint_residual": ["algebraic_constraint", "residual_form"],
    "consistent_initial_check": ["consistent_initial_conditions", "algebraic_constraint"],
    "solve_algebraic_variable": ["semi_explicit_dae", "algebraic_constraint"],
    "semi_explicit_residual": ["semi_explicit_dae", "residual_form"],
    "mass_matrix_singular": ["mass_matrix_form"],
    "mass_matrix_classify": ["mass_matrix_form"],
    "dae_residual": ["residual_form"],
    "algebraic_jacobian": ["algebraic_jacobian"],
    "index1_check": ["dae_index", "algebraic_jacobian"],
    "project_circle_constraint": ["projection_method", "algebraic_constraint"],
    "euler_projected_circle": ["projection_method", "algebraic_constraint"],
    "pendulum_constraint": ["constrained_pendulum", "algebraic_constraint"],
    "hidden_constraint_circle": ["hidden_constraint", "constrained_pendulum"],
    "baumgarte_correction": ["baumgarte_stabilization", "hidden_constraint"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "differential_algebraic_equations"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

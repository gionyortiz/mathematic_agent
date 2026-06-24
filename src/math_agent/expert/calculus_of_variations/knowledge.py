"""Knowledge base for the Calculus of Variations Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "calculus_of_variations": (
        "Calculus of variations studies how to optimize functionals, which are mappings "
        "from functions or paths to numbers. It is the foundation of geodesics, mechanics, "
        "optimal control, and many physics variational principles."
    ),
    "functional": (
        "A functional maps an entire function or path to a scalar value, such as "
        "J[y]=∫L(x,y,y')dx."
    ),
    "first_variation": (
        "The first variation measures the first-order change in a functional under a small "
        "perturbation of the path."
    ),
    "second_variation": (
        "The second variation measures the second-order change in a functional and helps classify "
        "stationary paths as minima, maxima, or saddle paths."
    ),
    "euler_lagrange_equation": (
        "The Euler-Lagrange equation is the necessary stationarity condition for a first-order "
        "functional: ∂L/∂y - d/dx(∂L/∂y') = 0."
    ),
    "variational_derivative": ("The variational derivative δJ/δy is the functional analogue of a gradient."),
    "stationary_path": ("A stationary path makes the first variation of a functional equal to zero."),
    "natural_boundary_condition": (
        "Natural boundary conditions arise when endpoint values are free. For a first-order "
        "functional, a common condition is ∂L/∂y'=0 at the free endpoint."
    ),
    "fixed_endpoint": (
        "Fixed endpoint problems constrain the path values at the boundary, so admissible variations vanish there."
    ),
    "free_endpoint": ("Free endpoint problems allow boundary values to vary, producing natural boundary conditions."),
    "shortest_path_functional": ("The shortest path in a plane minimizes arc length: J[y]=∫sqrt(1+(y')²)dx."),
    "geodesic": ("A geodesic is a locally shortest or stationary path under a metric."),
    "brachistochrone": ("The brachistochrone problem asks for the curve of fastest descent under gravity."),
    "action_principle": (
        "The principle of stationary action states that physical trajectories make the action "
        "S=∫L dt stationary."
    ),
    "lagrangian_mechanics": (
        "Lagrangian mechanics applies variational principles to physical systems using "
        "L = kinetic energy - potential energy."
    ),
    "optimal_control_bridge": (
        "Optimal control extends variational ideas to systems with controls, dynamics constraints, and objective functionals."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["calculus_of_variations", "functional", "euler_lagrange_equation"],
    "euler_lagrange_1d": ["euler_lagrange_equation", "first_variation"],
    "variational_derivative_1d": ["variational_derivative", "euler_lagrange_equation"],
    "stationary_path_1d": ["stationary_path", "euler_lagrange_equation"],
    "natural_boundary_condition": ["natural_boundary_condition", "free_endpoint"],
    "shortest_path_functional": ["shortest_path_functional", "geodesic"],
    "action_principle": ["action_principle", "lagrangian_mechanics"],
    "lagrangian_mechanics_bridge": ["lagrangian_mechanics", "action_principle"],
    "second_variation_concept": ["second_variation", "stationary_path"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "calculus_of_variations"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

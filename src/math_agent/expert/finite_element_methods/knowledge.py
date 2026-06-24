"""Knowledge base for the Finite Element Methods expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "finite_element_methods": (
        "Finite element methods approximate a boundary-value problem by dividing a domain into finite elements, "
        "choosing local basis functions, assembling a global system, and enforcing boundary conditions."
    ),
    "mesh": "A mesh partitions the domain into nodes, edges, elements, or cells over which local approximations are built.",
    "bar_element": "A linear 1D bar element has stiffness matrix (EA/L) [[1, -1], [-1, 1]].",
    "mass_matrix": "The consistent mass matrix distributes inertia using element shape functions; a lumped mass matrix concentrates mass at nodes.",
    "shape_functions": "Linear two-node bar shape functions in natural coordinates are N1=(1-xi)/2 and N2=(1+xi)/2.",
    "triangle_element": (
        "A linear triangular (CST) element stiffness for scalar diffusion is built from area and shape-function gradients."
    ),
    "stiffness_matrix": "The global stiffness matrix is formed by assembling element contributions into a shared nodal system.",
    "degrees_of_freedom": "The number of active degrees of freedom equals the number of nodes minus constrained nodes in a simple nodal model.",
    "load_vector": "Equivalent nodal loads are assembled by summing each element's load contribution at shared nodes.",
    "reaction_force": "Nodal reactions can be computed from r = K*u - f after solving the constrained displacement field.",
    "dirichlet_elimination": "Dirichlet boundary conditions are enforced by eliminating constrained rows and columns and shifting the right-hand side.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["finite_element_methods"],
    "uniform_mesh": ["mesh"],
    "degrees_of_freedom": ["degrees_of_freedom"],
    "bar_element_stiffness": ["bar_element", "stiffness_matrix"],
    "bar_element_mass_matrix": ["mass_matrix", "bar_element"],
    "bar_lumped_mass_vector": ["mass_matrix", "bar_element"],
    "bar_axial_stress": ["bar_element"],
    "bar_strain_energy": ["bar_element", "stiffness_matrix"],
    "linear_shape_functions": ["shape_functions"],
    "bar_chain_stiffness": ["bar_element", "stiffness_matrix"],
    "triangle_element_stiffness": ["triangle_element", "stiffness_matrix"],
    "uniform_bar_load_vector": ["load_vector"],
    "eliminate_dirichlet_bc": ["dirichlet_elimination", "stiffness_matrix"],
    "reaction_forces": ["reaction_force", "stiffness_matrix"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "finite_element_methods"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
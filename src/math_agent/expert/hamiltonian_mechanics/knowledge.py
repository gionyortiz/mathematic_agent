"""Knowledge base for the Hamiltonian Mechanics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "hamiltonian_mechanics": (
        "Hamiltonian mechanics is a phase-space formulation of classical mechanics using generalized "
        "coordinates q, canonical momenta p, and a Hamiltonian H(q,p,t)."
    ),
    "hamiltonian": (
        "The Hamiltonian is often the total energy expressed in phase-space variables, commonly H=T+V "
        "for conservative mechanical systems."
    ),
    "phase_space": (
        "Phase space is the space of canonical coordinates and momenta. For n degrees of freedom it has dimension 2n."
    ),
    "canonical_coordinates": (
        "Canonical coordinates are coordinate-momentum pairs (q,p) that satisfy Hamilton's equations."
    ),
    "hamilton_equations": (
        "Hamilton's equations are qdot=dH/dp and pdot=-dH/dq."
    ),
    "poisson_bracket": (
        "For one degree of freedom, the Poisson bracket is {f,g}=df/dq dg/dp - df/dp dg/dq."
    ),
    "hamiltonian_vector_field": (
        "The Hamiltonian vector field is X_H=(dH/dp,-dH/dq) in one canonical degree of freedom."
    ),
    "symplectic_structure": (
        "Hamiltonian flows preserve the symplectic structure, which encodes canonical area/volume preservation in phase space."
    ),
    "legendre_transform": (
        "The Hamiltonian is obtained from the Lagrangian by a Legendre transform: H=p qdot - L."
    ),
    "action": (
        "The phase-space action increment is p dq - H dt."
    ),
    "energy_conservation": (
        "Along Hamiltonian trajectories, dH/dt=dH/dt_explicit, so autonomous Hamiltonians are conserved."
    ),
    "harmonic_oscillator": (
        "The harmonic oscillator Hamiltonian is H=p^2/(2m)+kq^2/2, giving qdot=p/m and pdot=-kq."
    ),
    "symplectic_euler": (
        "Symplectic Euler is a first-order symplectic integrator that better preserves qualitative Hamiltonian structure than explicit Euler."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["hamiltonian_mechanics", "hamilton_equations", "phase_space"],
    "phase_space_dimension": ["phase_space"],
    "mechanical_hamiltonian": ["hamiltonian"],
    "hamilton_equations": ["hamilton_equations"],
    "hamilton_equations_evaluate": ["hamilton_equations"],
    "harmonic_oscillator": ["harmonic_oscillator", "hamilton_equations"],
    "poisson_bracket": ["poisson_bracket"],
    "poisson_bracket_evaluate": ["poisson_bracket"],
    "hamiltonian_vector_field": ["hamiltonian_vector_field", "hamilton_equations"],
    "energy_conservation_check": ["energy_conservation"],
    "explicit_time_derivative": ["energy_conservation"],
    "canonical_one_form": ["canonical_coordinates", "action"],
    "symplectic_matrix_2x2": ["symplectic_structure"],
    "symplectic_euler_step_oscillator": ["symplectic_euler", "harmonic_oscillator"],
    "legendre_quadratic": ["legendre_transform", "hamiltonian"],
    "action_phase_increment": ["action"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "hamiltonian_mechanics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

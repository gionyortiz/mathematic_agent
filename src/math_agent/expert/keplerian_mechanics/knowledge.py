"""Knowledge base for the Keplerian Mechanics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "keplerian_mechanics": (
        "Keplerian mechanics models two-body motion using conic sections and conserved quantities "
        "such as specific orbital energy and specific angular momentum."
    ),
    "vis_viva": "The vis-viva equation links speed, radius, semimajor axis, and gravitational parameter.",
    "specific_energy": "Specific orbital energy determines conic type and semimajor axis.",
    "kepler_equation": "For elliptic orbits, mean anomaly and eccentric anomaly satisfy M = E - e sin(E).",
    "orbital_elements": "Classical orbital elements parameterize size, shape, and orientation of an orbit.",
    "hohmann_transfer": "A Hohmann transfer is a two-impulse transfer between coplanar circular orbits.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["keplerian_mechanics"],
    "gravitational_parameter": ["keplerian_mechanics"],
    "circular_speed": ["keplerian_mechanics"],
    "escape_speed": ["keplerian_mechanics"],
    "orbital_period": ["keplerian_mechanics"],
    "mean_motion": ["keplerian_mechanics"],
    "vis_viva_speed": ["vis_viva"],
    "specific_orbital_energy": ["specific_energy"],
    "semimajor_axis_from_energy": ["specific_energy"],
    "periapsis_apoapsis_from_ae": ["orbital_elements"],
    "a_e_from_periapsis_apoapsis": ["orbital_elements"],
    "specific_angular_momentum_from_elements": ["orbital_elements"],
    "specific_angular_momentum_from_vectors": ["orbital_elements"],
    "eccentricity_vector": ["orbital_elements"],
    "orbit_classification": ["specific_energy", "orbital_elements"],
    "mean_anomaly_propagation": ["kepler_equation"],
    "solve_kepler_elliptic": ["kepler_equation"],
    "true_from_eccentric_anomaly": ["kepler_equation"],
    "eccentric_from_true_anomaly": ["kepler_equation"],
    "radius_from_true_anomaly": ["orbital_elements"],
    "radius_from_eccentric_anomaly": ["orbital_elements"],
    "perifocal_state": ["orbital_elements"],
    "state_to_coe": ["orbital_elements"],
    "hohmann_transfer": ["hohmann_transfer"],
    "plane_change_delta_v": ["keplerian_mechanics"],
    "synodic_period": ["keplerian_mechanics"],
    "sphere_of_influence": ["keplerian_mechanics"],
    "hill_radius": ["keplerian_mechanics"],
    "areal_velocity": ["keplerian_mechanics"],
    "hyperbolic_excess_and_c3": ["specific_energy"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "keplerian_mechanics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

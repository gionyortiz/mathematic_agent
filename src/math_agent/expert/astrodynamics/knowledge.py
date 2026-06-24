"""Knowledge base for the Astrodynamics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "astrodynamics": (
        "Astrodynamics studies the motion of spacecraft and celestial bodies using "
        "orbital mechanics, gravity, trajectory design, maneuvers, and propulsion math."
    ),
    "two_body_problem": (
        "The two-body problem models motion under the gravity of one dominant central body."
    ),
    "standard_gravitational_parameter": (
        "The standard gravitational parameter mu = GM combines gravitational constant and body mass."
    ),
    "circular_velocity": ("Circular orbital velocity is v = sqrt(mu/r)."),
    "escape_velocity": ("Escape velocity is v = sqrt(2mu/r)."),
    "orbital_period": ("For a Keplerian orbit, T = 2pi sqrt(a^3/mu)."),
    "mean_motion": ("Mean motion is n = sqrt(mu/a^3), measured in radians per second."),
    "vis_viva": ("The vis-viva equation is v^2 = mu(2/r - 1/a)."),
    "specific_orbital_energy": ("Specific orbital energy for a bound Keplerian orbit is epsilon = -mu/(2a)."),
    "hohmann_transfer": (
        "A Hohmann transfer is a two-impulse transfer between coplanar circular orbits."
    ),
    "sphere_of_influence": (
        "Sphere of influence approximates the region where a planet dominates spacecraft motion."
    ),
    "synodic_period": (
        "Synodic period is the time between repeated alignments of two orbiting bodies."
    ),
    "periapsis_apoapsis": (
        "For an ellipse, periapsis radius is a(1-e), and apoapsis radius is a(1+e)."
    ),
    "rocket_equation": ("Tsiolkovsky rocket equation is delta_v = Isp*g0*ln(m0/mf)."),
    "mission_design": (
        "Mission design combines orbital mechanics, propulsion, timing, constraints, and optimization."
    ),
}

RELATED: dict[str, list[str]] = {
    "leo_circular_velocity": ["circular_velocity", "standard_gravitational_parameter"],
    "circular_velocity": ["circular_velocity", "two_body_problem"],
    "escape_velocity": ["escape_velocity", "two_body_problem"],
    "orbital_period": ["orbital_period", "mean_motion"],
    "mean_motion": ["mean_motion", "orbital_period"],
    "vis_viva_velocity": ["vis_viva", "specific_orbital_energy"],
    "specific_orbital_energy": ["specific_orbital_energy", "vis_viva"],
    "semi_major_axis_from_state": ["vis_viva", "specific_orbital_energy"],
    "hohmann_transfer": ["hohmann_transfer", "vis_viva"],
    "hohmann_transfer_time": ["hohmann_transfer", "orbital_period"],
    "sphere_of_influence": ["sphere_of_influence", "mission_design"],
    "synodic_period": ["synodic_period", "mission_design"],
    "periapsis_apoapsis": ["periapsis_apoapsis"],
    "rocket_equation_final_mass": ["rocket_equation"],
    "propellant_mass_from_final": ["rocket_equation"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "astrodynamics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

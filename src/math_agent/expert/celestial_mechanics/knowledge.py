"""Knowledge base for the Celestial Mechanics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "celestial_mechanics": (
        "Celestial mechanics studies the motion of natural and artificial bodies under gravity, "
        "including planets, moons, asteroids, comets, stars, and spacecraft."
    ),
    "newtonian_gravity": ("Newtonian gravity states that two masses attract with force F=Gm1m2/r^2."),
    "two_body_problem": ("The two-body problem models two masses moving under their mutual gravitational attraction."),
    "standard_gravitational_parameter": ("The standard gravitational parameter is mu=GM and is used in orbital calculations."),
    "kepler_laws": ("Kepler's laws describe elliptical orbits, equal areas in equal times, and T^2 proportional to a^3."),
    "circular_velocity": ("Circular orbital velocity is v=sqrt(mu/r)."),
    "escape_velocity": ("Escape velocity is v=sqrt(2mu/r)."),
    "orbital_period": ("For a Keplerian orbit, orbital period is T=2*pi*sqrt(a^3/mu)."),
    "vis_viva": ("The vis-viva equation relates speed, radius, and semi-major axis: v^2=mu(2/r-1/a)."),
    "specific_orbital_energy": ("Specific orbital energy for a bound Keplerian orbit is epsilon=-mu/(2a)."),
    "specific_angular_momentum": ("For an ellipse, specific angular momentum is h=sqrt(mua(1-e^2))."),
    "periapsis_apoapsis": ("For an ellipse, periapsis is a(1-e) and apoapsis is a(1+e)."),
    "eccentricity": ("Orbital eccentricity measures deviation from circularity. For apsides, e=(ra-rp)/(ra+rp)."),
    "barycenter": ("The barycenter is the common center of mass around which two bodies orbit."),
    "hill_sphere": ("The Hill sphere approximates the region where a body's gravity dominates over its primary."),
    "roche_limit": ("The Roche limit estimates the distance inside which a satellite can be tidally disrupted."),
    "synodic_period": ("Synodic period is the time between repeated alignments of two orbiting bodies."),
    "orbital_resonance": ("Orbital resonance occurs when orbital periods form a near-ratio of small integers."),
    "reduced_mass": ("Reduced mass mu_red=m1m2/(m1+m2) simplifies two-body dynamics into an equivalent one-body problem."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["celestial_mechanics", "two_body_problem", "kepler_laws"],
    "gravitational_force": ["newtonian_gravity"],
    "standard_gravitational_parameter": ["standard_gravitational_parameter"],
    "circular_velocity": ["circular_velocity", "kepler_laws"],
    "escape_velocity": ["escape_velocity"],
    "orbital_period": ["orbital_period", "kepler_laws"],
    "vis_viva_velocity": ["vis_viva", "specific_orbital_energy"],
    "specific_orbital_energy": ["specific_orbital_energy", "vis_viva"],
    "specific_angular_momentum": ["specific_angular_momentum"],
    "periapsis_apoapsis": ["periapsis_apoapsis", "eccentricity"],
    "eccentricity_from_apsides": ["eccentricity", "periapsis_apoapsis"],
    "barycenter_two_body": ["barycenter", "two_body_problem"],
    "hill_sphere": ["hill_sphere"],
    "roche_limit_fluid": ["roche_limit"],
    "synodic_period": ["synodic_period"],
    "orbital_resonance_ratio": ["orbital_resonance"],
    "reduced_mass": ["reduced_mass", "two_body_problem"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "celestial_mechanics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

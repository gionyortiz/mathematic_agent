"""Knowledge base for Gravity Assist Mathematics expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "gravity_assist_mathematics": (
        "Gravity assist mathematics models planetary flybys as hyperbolic passages that rotate "
        "the spacecraft velocity vector in the planet frame and can increase or decrease heliocentric energy."
    ),
    "hyperbolic_excess_speed": "Hyperbolic excess speed v_inf is the asymptotic speed relative to a planet during flyby.",
    "turn_angle": "Flyby turn angle delta for hyperbola eccentricity e>1 is delta = 2*asin(1/e).",
    "hyperbola_eccentricity": "For flyby periapsis radius r_p: e = 1 + r_p*v_inf^2/mu.",
    "periapsis_speed": "Planet-frame periapsis speed is v_p = sqrt(v_inf^2 + 2*mu/r_p).",
    "b_plane": "The B-plane is a targeting plane normal to incoming v_inf used for flyby geometry control.",
    "leading_vs_trailing": (
        "Leading-side flybys tend to decrease heliocentric energy; trailing-side flybys tend to increase it "
        "for prograde planetary motion."
    ),
    "energy_exchange": "Energy gain/loss in heliocentric frame comes from rotating v_inf in the planet frame.",
    "patched_conics": "Patched-conics approximates trajectories by stitching two-body arcs around each dominant body.",
    "maximum_heliocentric_speed": "If outbound v_inf aligns with planet velocity, v_out,max = v_planet + v_inf.",
    "minimum_heliocentric_speed": "If outbound v_inf is anti-aligned with planet velocity, v_out,min = |v_planet - v_inf|.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["gravity_assist_mathematics", "energy_exchange", "patched_conics"],
    "turn_angle_from_e": ["turn_angle", "hyperbola_eccentricity"],
    "eccentricity_from_rp_vinf_mu": ["hyperbola_eccentricity", "hyperbolic_excess_speed"],
    "periapsis_speed": ["periapsis_speed", "hyperbolic_excess_speed"],
    "heliocentric_speed_bounds": [
        "maximum_heliocentric_speed",
        "minimum_heliocentric_speed",
        "energy_exchange",
    ],
    "leading_trailing_effect": ["leading_vs_trailing", "energy_exchange"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, ["gravity_assist_mathematics", "energy_exchange"])
    return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

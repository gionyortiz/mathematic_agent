"""Knowledge base for Mission Design Mathematics expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "mission_design_mathematics": "Mission design mathematics supports trajectory architecture, delta-v allocation, transfer timing, and launch energy metrics.",
    "delta_v_budget": "Total mission delta-v is the sum of maneuver components plus reserves/margins.",
    "mass_ratio": "Tsiolkovsky rocket equation: m0/mf = exp(delta_v / (Isp*g0)).",
    "propellant_fraction": "Propellant fraction is 1 - 1/(m0/mf) under ideal rocket equation assumptions.",
    "c3": "Launch energy C3 equals v_inf^2 where v_inf is hyperbolic excess speed.",
    "synodic_period": "Launch opportunities repeat on synodic period: T_syn = 1 / |1/T1 - 1/T2|.",
    "hohmann": "Hohmann transfer uses two impulses with half-ellipse transfer time t = pi*sqrt(a_t^3/mu).",
    "phase_angle": "A simple departure phase estimate is phi = 180 - 360*(t_transfer/T_target) degrees.",
    "plane_change": "Impulsive plane-change cost is delta_v = 2*v*sin(delta_i/2).",
    "escape_excess": "Hyperbolic excess relation: v_inf = sqrt(v_depart^2 - v_escape^2).",
    "sphere_of_influence": "Patched-conics SOI radius: r_soi = a*(m_planet/m_sun)^(2/5).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["mission_design_mathematics"],
    "delta_v_budget": ["delta_v_budget"],
    "mass_ratio": ["mass_ratio", "propellant_fraction"],
    "propellant_fraction": ["propellant_fraction", "mass_ratio"],
    "c3_from_vinf": ["c3"],
    "vinf_from_c3": ["c3"],
    "launch_window_synodic": ["synodic_period"],
    "hohmann_transfer_time": ["hohmann"],
    "hohmann_transfer_delta_v": ["hohmann"],
    "phase_angle_hohmann": ["phase_angle", "hohmann"],
    "plane_change_delta_v": ["plane_change"],
    "escape_excess_speed": ["escape_excess"],
    "departure_speed_from_vinf": ["escape_excess"],
    "sphere_of_influence": ["sphere_of_influence"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, ["mission_design_mathematics"])
    return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

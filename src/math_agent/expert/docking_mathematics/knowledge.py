"""Knowledge base for the Docking Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "docking_mathematics": (
        "Docking mathematics studies the relative motion, geometry, alignment, contact limits, "
        "and capture conditions needed for safe spacecraft docking."
    ),
    "relative_position": "Relative position is r_rel = r_chaser - r_target in a shared reference frame.",
    "relative_velocity": "Relative velocity is v_rel = v_chaser - v_target.",
    "range": "Range is the Euclidean magnitude of the relative position vector.",
    "range_rate": "Range rate is the projection of relative velocity onto the line-of-sight unit vector.",
    "closing_speed": "Closing speed is positive when range is decreasing: closing_speed = max(0, -range_rate).",
    "line_of_sight": "The line-of-sight unit vector points along the relative position vector.",
    "approach_cone": "An approach cone limits the angle between the chaser position vector and the docking axis.",
    "lateral_offset": "Lateral offset is the component of relative position perpendicular to the docking axis.",
    "axial_distance": "Axial distance is the projection of relative position onto the docking axis.",
    "alignment_error": "Alignment error measures angular mismatch between docking-port axes.",
    "quaternion_attitude_error": "Quaternion attitude error angle is 2 acos(|q1·q2|) for unit quaternions.",
    "soft_capture": "Soft capture is the initial compliant docking condition, with position, angle, and velocity inside limits.",
    "hard_capture": "Hard capture is the rigid locked docking condition, normally with tighter residual errors than soft capture.",
    "contact_impulse": "A simplified contact impulse estimate is J ≈ m|v|(1+e), where e is coefficient of restitution.",
    "docking_kinetic_energy": "Docking kinetic energy is KE = 1/2 m v² using relative closing speed.",
    "keepout_zone": "A keep-out zone is a protected spherical or geometric region around a spacecraft.",
    "capture_corridor": "A capture corridor constrains lateral offset and axial distance during final approach.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["docking_mathematics", "relative_position", "soft_capture"],
    "relative_position": ["relative_position"],
    "relative_velocity": ["relative_velocity"],
    "range_from_vector": ["range"],
    "range_rate": ["range_rate", "line_of_sight"],
    "closing_speed": ["closing_speed", "range_rate"],
    "time_to_contact": ["closing_speed"],
    "line_of_sight": ["line_of_sight"],
    "lateral_offset": ["lateral_offset", "capture_corridor"],
    "axial_distance": ["axial_distance", "capture_corridor"],
    "approach_cone_check": ["approach_cone"],
    "alignment_angle": ["alignment_error"],
    "quaternion_error_angle": ["quaternion_attitude_error"],
    "soft_capture_check": ["soft_capture"],
    "hard_capture_check": ["hard_capture"],
    "contact_impulse": ["contact_impulse"],
    "docking_kinetic_energy": ["docking_kinetic_energy"],
    "safe_approach_speed": ["closing_speed", "soft_capture"],
    "keepout_sphere_check": ["keepout_zone"],
    "capture_corridor_check": ["capture_corridor", "lateral_offset", "axial_distance"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "docking_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

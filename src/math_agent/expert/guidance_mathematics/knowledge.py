"""Knowledge base for the Guidance Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "guidance_mathematics": (
        "Guidance mathematics studies the geometry and dynamics used to steer a vehicle, interceptor, "
        "robot, or projectile toward a target or desired path."
    ),
    "relative_state": (
        "Relative guidance state often uses r = target position - interceptor position and "
        "v = target velocity - interceptor velocity."
    ),
    "line_of_sight": (
        "The line-of-sight vector points from the interceptor to the target; its unit vector gives bearing direction."
    ),
    "line_of_sight_rate": (
        "In 2D, line-of-sight angular rate is lambda_dot=(r_x*v_y-r_y*v_x)/|r|^2."
    ),
    "range_rate": (
        "Range rate is the projection of relative velocity onto the line-of-sight unit vector."
    ),
    "closing_speed": (
        "Closing speed is positive when range decreases, usually V_c=max(0,-range_rate)."
    ),
    "time_to_go": ("A simple time-to-go estimate is t_go=range/closing_speed."),
    "pure_pursuit": (
        "Pure pursuit commands motion directly toward the current target line of sight."
    ),
    "lead_angle": (
        "Lead pursuit points ahead of the target so the interceptor and target arrive at the intercept point together."
    ),
    "proportional_navigation": (
        "Proportional navigation commands lateral acceleration proportional to closing speed and LOS rate: a=N*V_c*lambda_dot."
    ),
    "augmented_proportional_navigation": (
        "Augmented proportional navigation adds target-acceleration compensation to the basic PN command."
    ),
    "navigation_constant": ("The navigation constant N scales proportional-navigation responsiveness."),
    "turn_geometry": (
        "For coordinated planar turning, lateral acceleration and turn radius satisfy a=v^2/R and a=v*omega."
    ),
    "heading_error": (
        "Heading error is the signed angular difference between desired and current heading, often normalized to [-180,180]."
    ),
    "closest_approach": (
        "Closest approach under constant relative velocity minimizes |r+v*t|."
    ),
    "miss_distance": (
        "Miss distance is the minimum separation achieved under the assumed guidance or straight-line motion model."
    ),
    "zero_effort_miss": (
        "Zero-effort miss is the projected future miss vector if no further corrective acceleration is applied."
    ),
    "intercept_geometry": (
        "Constant-speed intercept solves |r+v_t*t|=v_i*t for a nonnegative intercept time."
    ),
    "capture_cone": (
        "A capture cone limits acceptable approach geometry by bounding the angle between the LOS vector and a desired axis."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["guidance_mathematics", "proportional_navigation", "line_of_sight"],
    "relative_state": ["relative_state", "range_rate", "closing_speed"],
    "range_from_vector": ["relative_state"],
    "line_of_sight": ["line_of_sight"],
    "bearing_angle": ["line_of_sight"],
    "range_rate": ["range_rate", "line_of_sight"],
    "closing_speed": ["closing_speed", "range_rate"],
    "los_rate_2d": ["line_of_sight_rate"],
    "time_to_go": ["time_to_go", "closing_speed"],
    "pure_pursuit_heading": ["pure_pursuit", "line_of_sight"],
    "lead_angle": ["lead_angle", "intercept_geometry"],
    "proportional_navigation": ["proportional_navigation", "line_of_sight_rate"],
    "augmented_proportional_navigation": [
        "augmented_proportional_navigation",
        "proportional_navigation",
    ],
    "navigation_constant_from_command": ["navigation_constant", "proportional_navigation"],
    "turn_radius": ["turn_geometry"],
    "lateral_acceleration": ["turn_geometry"],
    "heading_error": ["heading_error"],
    "closest_approach": ["closest_approach", "miss_distance"],
    "miss_distance_line": ["miss_distance", "closest_approach"],
    "constant_speed_intercept_time": ["intercept_geometry"],
    "intercept_possible_speed": ["intercept_geometry"],
    "zero_effort_miss": ["zero_effort_miss"],
    "capture_cone_check": ["capture_cone"],
    "pursuit_update": ["pure_pursuit"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "guidance_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

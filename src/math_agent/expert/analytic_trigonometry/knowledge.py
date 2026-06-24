"""Knowledge base for the Analytic Trigonometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "analytic_trigonometry": (
        "Analytic trigonometry studies trigonometric functions through algebraic, "
        "coordinate, unit-circle, and identity-based methods."
    ),
    "angle_conversion": (
        "Degrees and radians are related by radians = degrees * pi/180 and degrees = radians * 180/pi."
    ),
    "unit_circle": (
        "On the unit circle, cos(theta) is the x-coordinate and sin(theta) is the y-coordinate."
    ),
    "sine": (
        "Sine gives the y-coordinate on the unit circle and opposite/hypotenuse in a right triangle."
    ),
    "cosine": (
        "Cosine gives the x-coordinate on the unit circle and adjacent/hypotenuse in a right triangle."
    ),
    "tangent": ("Tangent is sin(theta)/cos(theta), or opposite/adjacent in a right triangle."),
    "inverse_sine": ("Inverse sine returns the principal angle whose sine is the given value."),
    "inverse_cosine": ("Inverse cosine returns the principal angle whose cosine is the given value."),
    "inverse_tangent": ("Inverse tangent returns the principal angle whose tangent is the given value."),
    "pythagorean_identity": (
        "The core identity sin^2(theta) + cos^2(theta) = 1 follows from the unit circle equation."
    ),
    "angle_sum_identity": (
        "Angle-sum identities include sin(a+b)=sin(a)cos(b)+cos(a)sin(b) and "
        "cos(a+b)=cos(a)cos(b)-sin(a)sin(b)."
    ),
    "double_angle_identity": (
        "Double-angle identities include sin(2theta)=2sin(theta)cos(theta) and cos(2theta)=cos^2(theta)-sin^2(theta)."
    ),
    "law_of_sines": ("The law of sines states a/sin(A)=b/sin(B)=c/sin(C)."),
    "law_of_cosines": ("The law of cosines states c^2=a^2+b^2-2ab cos(C)."),
    "triangle_area": ("Triangle area from two sides and included angle is A = 1/2 ab sin(C)."),
    "right_triangle": (
        "Right-triangle trigonometry relates opposite, adjacent, hypotenuse, and acute angles."
    ),
    "sinusoidal_function": (
        "A sinusoidal function y=A sin(Bx+C) has amplitude |A| and period 2pi/|B|."
    ),
    "sinusoidal_period": ("For y=sin(Bx), the period is 2pi/|B|."),
}

RELATED: dict[str, list[str]] = {
    "degrees_to_radians": ["angle_conversion"],
    "radians_to_degrees": ["angle_conversion"],
    "unit_circle": ["unit_circle", "sine", "cosine", "tangent"],
    "sin_degrees": ["sine", "unit_circle"],
    "cos_degrees": ["cosine", "unit_circle"],
    "tan_degrees": ["tangent", "unit_circle"],
    "inverse_sin": ["inverse_sine", "sine"],
    "inverse_cos": ["inverse_cosine", "cosine"],
    "inverse_tan": ["inverse_tangent", "tangent"],
    "pythagorean_identity_check": ["pythagorean_identity", "unit_circle"],
    "angle_sum_sin": ["angle_sum_identity"],
    "angle_sum_cos": ["angle_sum_identity"],
    "double_angle_sin": ["double_angle_identity"],
    "double_angle_cos": ["double_angle_identity"],
    "law_of_cosines": ["law_of_cosines", "triangle_area"],
    "law_of_sines": ["law_of_sines"],
    "triangle_area_sas": ["triangle_area"],
    "right_triangle_from_legs": ["right_triangle", "sine", "cosine", "tangent"],
    "sinusoid_value": ["sinusoidal_function"],
    "period_from_b": ["sinusoidal_period", "sinusoidal_function"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "analytic_trigonometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Hyperbolic Trigonometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "hyperbolic_trigonometry": (
        "Hyperbolic trigonometry studies hyperbolic functions and trigonometry of triangles "
        "in spaces with constant negative curvature."
    ),
    "hyperbolic_functions": "Hyperbolic functions are defined via exponentials: sinh(x) and cosh(x).",
    "hyperbolic_sine": "sinh(x)=(e^x-e^-x)/2.",
    "hyperbolic_cosine": "cosh(x)=(e^x+e^-x)/2.",
    "hyperbolic_tangent": "tanh(x)=sinh(x)/cosh(x).",
    "inverse_hyperbolic_functions": "Inverse hyperbolic functions include arsinh, arcosh, and artanh.",
    "hyperbolic_identities": "Fundamental identity: cosh^2(x)-sinh^2(x)=1.",
    "addition_formulas": "sinh(x+y), cosh(x+y), and tanh(x+y) follow standard hyperbolic addition formulas.",
    "double_angle_formulas": "sinh(2x), cosh(2x), tanh(2x) follow hyperbolic double-angle formulas.",
    "right_hyperbolic_triangle": "Right hyperbolic triangles satisfy cosh(c/R)=cosh(a/R)cosh(b/R).",
    "hyperbolic_law_of_cosines": "cosh(c/R)=cosh(a/R)cosh(b/R)-sinh(a/R)sinh(b/R)cos(C).",
    "hyperbolic_law_of_sines": "sinh(a/R)/sin(A)=sinh(b/R)/sin(B)=sinh(c/R)/sin(C).",
    "angle_defect": "Hyperbolic triangle defect is 180-(A+B+C) in degrees.",
    "hyperbolic_triangle_area": "Hyperbolic triangle area equals R^2 times defect in radians.",
    "angle_of_parallelism": "Pi(d)=2*arctan(exp(-d/R)).",
    "hyperbolic_circle": "Circumference: 2*pi*R*sinh(r/R), area: 2*pi*R^2*(cosh(r/R)-1).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["hyperbolic_trigonometry", "hyperbolic_functions", "hyperbolic_law_of_cosines"],
    "sinh": ["hyperbolic_sine", "hyperbolic_functions"],
    "cosh": ["hyperbolic_cosine", "hyperbolic_functions"],
    "tanh": ["hyperbolic_tangent"],
    "coth": ["hyperbolic_functions"],
    "sech": ["hyperbolic_functions"],
    "csch": ["hyperbolic_functions"],
    "arsinh": ["inverse_hyperbolic_functions"],
    "arcosh": ["inverse_hyperbolic_functions"],
    "artanh": ["inverse_hyperbolic_functions"],
    "identity_cosh_squared_minus_sinh_squared": ["hyperbolic_identities"],
    "sinh_addition": ["addition_formulas"],
    "cosh_addition": ["addition_formulas"],
    "tanh_addition": ["addition_formulas"],
    "double_angle_sinh": ["double_angle_formulas"],
    "double_angle_cosh": ["double_angle_formulas"],
    "double_angle_tanh": ["double_angle_formulas"],
    "right_triangle_hypotenuse": ["right_hyperbolic_triangle"],
    "right_triangle_missing_leg": ["right_hyperbolic_triangle"],
    "right_triangle_angle_from_side_hypotenuse": ["right_hyperbolic_triangle"],
    "law_cosines_side": ["hyperbolic_law_of_cosines"],
    "law_cosines_angle": ["hyperbolic_law_of_cosines"],
    "law_sines_side": ["hyperbolic_law_of_sines"],
    "law_sines_angle": ["hyperbolic_law_of_sines"],
    "triangle_defect": ["angle_defect"],
    "triangle_area_from_angles": ["hyperbolic_triangle_area", "angle_defect"],
    "angle_of_parallelism": ["angle_of_parallelism"],
    "hyperbolic_circle_circumference": ["hyperbolic_circle"],
    "hyperbolic_disk_area": ["hyperbolic_circle"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "hyperbolic_trigonometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

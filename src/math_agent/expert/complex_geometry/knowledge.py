"""Knowledge base for the Complex Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "complex_geometry": (
        "Complex geometry studies geometric structures represented using complex numbers, "
        "including points in the complex plane, rotations, circles, lines, Mobius transformations, "
        "cross-ratios, inversions, and conformal local geometry."
    ),
    "complex_plane": ("The complex plane identifies z=x+iy with the point (x,y) in R^2."),
    "complex_distance": ("Distance between complex points z1 and z2 is |z2-z1|."),
    "complex_midpoint": ("The midpoint between complex points z1 and z2 is (z1+z2)/2."),
    "complex_angle": ("The direction angle from z1 to z2 is arg(z2-z1)."),
    "rotation": ("Multiplication by e^(i*theta) rotates a complex point by angle theta around the origin."),
    "scaling": ("Multiplication by a positive real factor scales distance from the origin."),
    "translation": ("Adding a complex number translates every point by that vector."),
    "complex_affine_map": (
        "A complex affine map has form w=a*z+b. It combines rotation, scaling, and translation when a!=0."
    ),
    "mobius_transformation": (
        "A Mobius transformation has form w=(a*z+b)/(c*z+d), with ad-bc!=0. "
        "It maps generalized circles to generalized circles."
    ),
    "mobius_fixed_points": ("Fixed points of a Mobius map satisfy z=(a*z+b)/(c*z+d)."),
    "cross_ratio": ("The cross-ratio is an invariant of four complex points under Mobius transformations."),
    "complex_circle": ("A circle in the complex plane has equation |z-c|=r."),
    "complex_line": (
        "A line through complex points z1,z2 can be written z(t)=z1+t*(z2-z1), where t is real."
    ),
    "circle_inversion": ("Circle inversion maps z to c + r^2*(z-c)/|z-c|^2 relative to center c and radius r."),
    "reflection": (
        "Reflection across the real axis maps z to conjugate(z); reflection across the imaginary axis maps x+iy to -x+iy."
    ),
    "conformal_geometry": (
        "A holomorphic map with nonzero derivative locally acts like a rotation and scaling, preserving angles."
    ),
    "riemann_sphere": (
        "The Riemann sphere adds a point at infinity to the complex plane, allowing Mobius transformations to act globally."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["complex_geometry", "complex_plane", "mobius_transformation"],
    "complex_distance": ["complex_distance", "complex_plane"],
    "complex_midpoint": ["complex_midpoint", "complex_plane"],
    "complex_angle": ["complex_angle", "complex_plane"],
    "rotate_point": ["rotation", "complex_plane"],
    "scale_point": ["scaling", "complex_plane"],
    "translate_point": ["translation", "complex_plane"],
    "affine_map": ["complex_affine_map", "rotation", "scaling", "translation"],
    "mobius_transform": ["mobius_transformation", "riemann_sphere"],
    "mobius_fixed_points": ["mobius_fixed_points", "mobius_transformation"],
    "cross_ratio": ["cross_ratio", "mobius_transformation"],
    "circle_from_center_radius": ["complex_circle"],
    "point_on_circle": ["complex_circle", "complex_distance"],
    "line_through_complex_points": ["complex_line", "complex_angle"],
    "circle_inversion": ["circle_inversion", "complex_circle"],
    "reflect_real_axis": ["reflection"],
    "reflect_imaginary_axis": ["reflection"],
    "conformal_local_geometry": ["conformal_geometry"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "complex_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Integral Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "integral_geometry": (
        "Integral geometry studies geometric quantities through integrals over families of lines, planes, "
        "submanifolds, or motions, connecting geometry with measure, probability, and tomography."
    ),
    "crofton_formula": (
        "Crofton formulas express length, area, or other geometric measures as averages of intersection counts "
        "with random lines or flats."
    ),
    "cauchy_projection_formula": (
        "Cauchy projection formulas relate perimeter or surface area to average projection size."
    ),
    "radon_transform": (
        "The Radon transform integrates a function over hyperplanes, forming the mathematical basis of many tomography methods."
    ),
    "mean_width": "Mean width is an average projection width of a convex body over directions.",
    "intrinsic_volumes": (
        "Intrinsic volumes are motion-invariant valuations appearing in Steiner and kinematic formulas."
    ),
    "steiner_formula": (
        "The planar Steiner formula is A(K+rB)=A(K)+P(K)*r+pi*chi(K)*r^2 under the usual smooth/convex assumptions."
    ),
    "tube_formula": "Tube formulas describe the volume or area of neighborhoods around submanifolds.",
    "buffon_needle": (
        "Buffon's needle problem links crossing probabilities to length through integral-geometric averaging."
    ),
    "mean_chord_length": (
        "Mean chord length formulas relate average line intersections with volume, area, perimeter, or surface area."
    ),
    "isoperimetric_inequality": (
        "The planar isoperimetric inequality says P^2 >= 4*pi*A, with equality for circles."
    ),
    "euler_characteristic": (
        "Euler characteristic is a topological valuation; for many planar regions, chi=components-holes."
    ),
    "valuation": (
        "A valuation is an additive functional satisfying phi(A union B)=phi(A)+phi(B)-phi(A intersect B) when the sets are suitable."
    ),
    "kinematic_formula": (
        "Kinematic formulas compute averages of valuations over random motions or positions of bodies."
    ),
    "geometric_tomography": (
        "Geometric tomography studies reconstruction of geometric objects from projections, sections, or transforms."
    ),
    "hilbert_schmidt_rank": (
        "Finite sampled transform matrices can be analyzed with rank as a diagnostic of degeneracy or separability."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["integral_geometry", "crofton_formula", "radon_transform"],
    "crofton_length_from_line_integral": ["crofton_formula"],
    "crofton_line_integral_from_length": ["crofton_formula"],
    "mean_width_from_perimeter": ["cauchy_projection_formula", "mean_width"],
    "perimeter_from_mean_width": ["cauchy_projection_formula", "mean_width"],
    "surface_area_from_mean_projection": ["cauchy_projection_formula"],
    "mean_projection_from_surface_area": ["cauchy_projection_formula"],
    "radon_transform_disk": ["radon_transform", "geometric_tomography"],
    "circle_chord_length": ["radon_transform"],
    "steiner_area_planar": ["steiner_formula"],
    "steiner_perimeter_planar": ["steiner_formula"],
    "intrinsic_volumes_2d": ["intrinsic_volumes", "steiner_formula"],
    "steiner_from_intrinsic_2d": ["intrinsic_volumes", "steiner_formula"],
    "tube_area_plane_curve": ["tube_formula"],
    "buffon_needle_probability": ["buffon_needle", "crofton_formula"],
    "mean_chord_length_planar": ["mean_chord_length"],
    "mean_chord_length_3d": ["mean_chord_length"],
    "isoperimetric_ratio": ["isoperimetric_inequality"],
    "isoperimetric_deficit": ["isoperimetric_inequality"],
    "euler_characteristic_planar": ["euler_characteristic", "valuation"],
    "valuation_union": ["valuation"],
    "rectangle_projection_width": ["cauchy_projection_formula", "mean_width"],
    "sampled_transform_rank": ["hilbert_schmidt_rank", "radon_transform"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "integral_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Algebraic Geometry Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "algebraic_geometry": (
        "Algebraic geometry studies geometric shapes defined by polynomial equations. "
        "It connects algebraic objects such as ideals and rings with geometric objects "
        "such as varieties and curves."
    ),
    "variety": "A variety is a geometric object described as the common zero set of polynomial equations.",
    "affine_variety": "An affine variety is the set of common zeros of polynomials in affine space.",
    "projective_variety": (
        "A projective variety is the common zero set of homogeneous polynomials in projective space."
    ),
    "zero_set": (
        "The zero set V(S) of a set of polynomials S is the set of all points where every polynomial in S vanishes."
    ),
    "ideal": (
        "An ideal is a subset of a ring closed under addition and multiplication by arbitrary ring elements. "
        "Ideals encode polynomial constraints."
    ),
    "coordinate_ring": (
        "The coordinate ring of an affine variety is the polynomial ring modulo the ideal of functions "
        "that vanish on the variety."
    ),
    "zariski_topology": (
        "The Zariski topology is a topology where closed sets are algebraic sets defined by polynomial equations."
    ),
    "groebner_basis": (
        "A Groebner basis is a special generating set for an ideal that supports elimination, solving, and simplification."
    ),
    "singularity": (
        "A singular point is a point where a variety fails to be smooth. For a plane curve f=0, singular points satisfy "
        "f=0 and all first partial derivatives equal 0."
    ),
    "tangent_line": (
        "A tangent line approximates a curve at a point. In algebraic geometry it can be studied using derivatives "
        "or the lowest-degree nonzero terms of a polynomial."
    ),
    "homogeneous_polynomial": "A homogeneous polynomial has all terms of the same total degree.",
    "projective_geometry": (
        "Projective geometry uses homogeneous coordinates where scalar multiples represent the same point."
    ),
    "dimension": (
        "Dimension measures the degrees of freedom of an algebraic variety. A rough heuristic is variables minus "
        "independent equations."
    ),
    "curve_intersection": (
        "Curve intersection studies common solutions of polynomial equations, often including multiplicity."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["algebraic_geometry", "variety", "ideal"],
    "zero_set": ["zero_set", "affine_variety"],
    "polynomial_system": ["zero_set", "affine_variety", "ideal"],
    "curve_intersection": ["curve_intersection", "zero_set"],
    "singular_points_plane_curve": ["singularity", "tangent_line"],
    "tangent_line_plane_curve": ["tangent_line", "singularity"],
    "homogeneous_check": ["homogeneous_polynomial", "projective_variety"],
    "projective_normalize_point": ["projective_geometry", "projective_variety"],
    "groebner_basis": ["groebner_basis", "ideal"],
    "dimension_heuristic": ["dimension", "variety"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "algebraic_geometry"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

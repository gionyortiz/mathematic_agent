"""Knowledge base for the Elliptic Curves Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "elliptic_curves": (
        "An elliptic curve is a nonsingular algebraic curve of genus one with a specified point. "
        "In many elementary and cryptographic settings it is written in short Weierstrass form y^2=x^3+ax+b."
    ),
    "short_weierstrass_form": (
        "Short Weierstrass form is y^2=x^3+ax+b, usually over the real numbers or a finite field F_p."
    ),
    "discriminant": (
        "For y^2=x^3+ax+b, the discriminant is Delta=-16(4a^3+27b^2). The curve is nonsingular when Delta!=0."
    ),
    "nonsingularity": (
        "Nonsingularity means the curve has no cusp or self-intersection. In short Weierstrass form this requires 4a^3+27b^2!=0."
    ),
    "j_invariant": (
        "The j-invariant classifies elliptic curves up to isomorphism over algebraic closures in many settings."
    ),
    "elliptic_curve_point": (
        "A point on an elliptic curve satisfies the curve equation. Over F_p, the equation is checked modulo p."
    ),
    "point_at_infinity": (
        "The point at infinity is the identity element of the elliptic-curve group law."
    ),
    "group_law": (
        "The elliptic-curve group law defines addition of points using chord-and-tangent geometry or equivalent finite-field formulas."
    ),
    "point_negation": (
        "For short Weierstrass curves, the inverse of (x,y) over F_p is (x,-y mod p)."
    ),
    "point_addition": (
        "Point addition over F_p uses a slope lambda and formulas x3=lambda^2-x1-x2 and y3=lambda(x1-x3)-y1."
    ),
    "point_doubling": (
        "Point doubling uses the tangent slope lambda=(3x1^2+a)/(2y1) over the field."
    ),
    "scalar_multiplication": (
        "Scalar multiplication kP means adding point P to itself k times, commonly computed by double-and-add."
    ),
    "point_order": (
        "The order of a point P is the smallest positive n such that nP is the point at infinity."
    ),
    "finite_field_curve": (
        "An elliptic curve over F_p uses arithmetic modulo prime p."
    ),
    "point_counting": (
        "Point counting over F_p counts all affine solutions plus the point at infinity."
    ),
    "ecdh": (
        "ECDH uses scalar multiplication: parties share a base point G, exchange aG and bG, and compute abG."
    ),
    "modular_inverse": (
        "Finite-field point addition requires modular inverses for slope denominators."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["elliptic_curves", "short_weierstrass_form", "group_law"],
    "discriminant": ["discriminant", "nonsingularity"],
    "nonsingular_check": ["nonsingularity", "discriminant"],
    "j_invariant": ["j_invariant", "discriminant"],
    "real_point_check": ["elliptic_curve_point", "short_weierstrass_form"],
    "finite_point_check": ["finite_field_curve", "elliptic_curve_point"],
    "point_negate": ["point_negation", "point_at_infinity"],
    "point_add": ["point_addition", "group_law"],
    "point_double": ["point_doubling", "group_law"],
    "scalar_multiply": ["scalar_multiplication", "group_law"],
    "point_order": ["point_order", "scalar_multiplication"],
    "count_points": ["point_counting", "finite_field_curve"],
    "ecdh_shared": ["ecdh", "scalar_multiplication"],
    "mod_inverse": ["modular_inverse"],
    "curve_rhs": ["short_weierstrass_form", "finite_field_curve"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "elliptic_curves"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
"""Knowledge base for the Geometric Algebra expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "geometric_algebra": (
        "Geometric algebra unifies vectors, complex-like bivectors, and multivectors under the geometric product."
    ),
    "geometric_product": (
        "For vectors a and b, the geometric product is ab = a·b + a∧b, combining inner and outer products."
    ),
    "inner_product": "The inner product a·b is the symmetric scalar part of ab.",
    "outer_product": "The outer product a∧b is the antisymmetric bivector part of ab.",
    "bivector": "A bivector represents an oriented plane element, analogous to signed area in 2D.",
    "multivector": "A multivector is a sum of elements of different grades (scalar, vector, bivector, ...).",
    "rotor": "A rotor encodes rotations via sandwiching: v' = R v R~ where R~ is reverse of R.",
    "reflection": "Reflection of vector v across unit normal n is v' = v - 2(v·n)n.",
    "norm": "Vector norm is ||v|| = sqrt(v·v).",
    "inverse": "For nonzero vector v, v^{-1} = v/(v·v).",
}

RELATED: dict[str, list[str]] = {
    "definition": ["geometric_algebra"],
    "geometric_product_2d": ["geometric_product", "inner_product", "outer_product"],
    "inner_product_2d": ["inner_product"],
    "outer_product_2d": ["outer_product", "bivector"],
    "norm_2d": ["norm", "inner_product"],
    "inverse_vector_2d": ["inverse", "norm"],
    "rotor_from_angle": ["rotor", "bivector"],
    "reflection_2d": ["reflection", "inner_product"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, ["geometric_algebra"])
    return [KNOWLEDGE[k] for k in keys if k in KNOWLEDGE]

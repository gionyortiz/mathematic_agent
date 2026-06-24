"""Knowledge base for the Interval Arithmetic Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "interval_arithmetic": (
        "Interval arithmetic computes with closed sets of possible values rather than single numbers, "
        "producing enclosures that contain all possible exact results under the modeled operations."
    ),
    "interval_analysis": (
        "Interval analysis studies interval methods for verified computation, range enclosure, root finding, "
        "constraint solving, and global optimization."
    ),
    "closed_interval": "A closed real interval [a,b] contains all real x satisfying a <= x <= b.",
    "dependency_problem": (
        "Dependency appears when the same variable occurs multiple times in an interval expression, often widening enclosures."
    ),
    "outward_rounding": (
        "Outward rounding adjusts floating-point endpoints outward so computed intervals rigorously contain exact results."
    ),
    "interval_extension": (
        "A natural interval extension replaces real operations with interval operations to enclose function ranges."
    ),
    "inclusion_isotonicity": (
        "If X subset Y then F(X) subset F(Y) for inclusion-isotonic interval extensions."
    ),
    "interval_newton_method": (
        "Interval Newton methods use derivative bounds to contract intervals while preserving all roots."
    ),
    "contractor": (
        "A contractor maps a box to a subset box that removes values inconsistent with constraints."
    ),
    "validated_numerics": (
        "Validated numerics produces mathematically guaranteed bounds despite floating-point uncertainty."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["interval_arithmetic", "interval_analysis", "dependency_problem"],
    "interval_check": ["closed_interval"],
    "interval_width": ["closed_interval"],
    "interval_midpoint": ["closed_interval"],
    "interval_radius": ["closed_interval"],
    "contains_point": ["closed_interval"],
    "interval_subset": ["closed_interval", "inclusion_isotonicity"],
    "interval_hull": ["closed_interval"],
    "interval_intersection": ["closed_interval"],
    "interval_distance": ["closed_interval"],
    "interval_add": ["interval_extension"],
    "interval_subtract": ["interval_extension"],
    "interval_multiply": ["interval_extension"],
    "interval_divide": ["interval_extension"],
    "interval_reciprocal": ["interval_extension"],
    "interval_scale": ["interval_extension"],
    "interval_power_integer": ["interval_extension"],
    "interval_absolute": ["interval_extension"],
    "interval_sqrt": ["interval_extension"],
    "interval_exp": ["interval_extension"],
    "interval_log": ["interval_extension"],
    "interval_sin": ["interval_extension"],
    "interval_cos": ["interval_extension"],
    "linear_range": ["interval_extension"],
    "quadratic_range": ["interval_extension"],
    "polynomial_interval_extension": ["interval_extension", "dependency_problem"],
    "interval_dot_product": ["interval_extension"],
    "interval_vector_norm_bound": ["validated_numerics"],
    "interval_bisect": ["interval_newton_method"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "interval_arithmetic"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

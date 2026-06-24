"""Knowledge base for the Dimensional Analysis Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "dimensional_analysis": (
        "Dimensional analysis studies physical quantities by their base dimensions, helping validate equations, derive scaling laws, and construct dimensionless groups."
    ),
    "base_dimensions": (
        "Common SI base dimensions include mass M, length L, time T, electric current I, temperature Theta, amount N, and luminous intensity J."
    ),
    "derived_dimensions": (
        "Derived dimensions are built from base dimensions, such as force M L T^-2 and energy M L^2 T^-2."
    ),
    "dimensional_homogeneity": (
        "An equation is dimensionally homogeneous when every additive term and both sides of the equation have the same dimensions."
    ),
    "dimensionless_quantity": (
        "A dimensionless quantity has all base-dimension exponents equal to zero."
    ),
    "buckingham_pi_theorem": (
        "Buckingham Pi theorem states that a problem with n variables and rank r independent dimensions can be rewritten with n-r dimensionless groups."
    ),
    "scaling_laws": (
        "Scaling laws describe how one quantity changes when another characteristic scale changes."
    ),
    "unit_consistency": (
        "Unit consistency means quantities combined by addition or equality share compatible dimensions."
    ),
    "reynolds_number": (
        "Reynolds number Re=rho*v*L/mu is dimensionless and compares inertial to viscous effects."
    ),
    "froude_number": (
        "Froude number compares inertial and gravitational effects, commonly Fr=v/sqrt(gL)."
    ),
    "mach_number": (
        "Mach number is velocity divided by speed of sound, so it is dimensionless."
    ),
    "force_dimension": (
        "Force has dimension M L T^-2."
    ),
    "energy_dimension": (
        "Energy has dimension M L^2 T^-2."
    ),
    "power_dimension": (
        "Power has dimension M L^2 T^-3."
    ),
    "pressure_dimension": (
        "Pressure has dimension M L^-1 T^-2."
    ),
    "density_dimension": (
        "Density has dimension M L^-3."
    ),
    "frequency_dimension": (
        "Frequency has dimension T^-1."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["dimensional_analysis", "base_dimensions", "dimensional_homogeneity"],
    "dimension_quantity": ["derived_dimensions", "base_dimensions"],
    "dimension_multiply": ["derived_dimensions"],
    "dimension_divide": ["derived_dimensions"],
    "dimension_power": ["derived_dimensions"],
    "check_same_dimension": ["dimensional_homogeneity", "unit_consistency"],
    "check_equation_dimension": ["dimensional_homogeneity", "unit_consistency"],
    "is_dimensionless": ["dimensionless_quantity"],
    "buckingham_pi_count": ["buckingham_pi_theorem"],
    "reynolds_dimensionless_check": ["reynolds_number", "dimensionless_quantity"],
    "froude_dimensionless_check": ["froude_number", "dimensionless_quantity"],
    "mach_dimensionless_check": ["mach_number", "dimensionless_quantity"],
    "scale_ratio_power_law": ["scaling_laws"],
    "pendulum_period_dimension": ["scaling_laws"],
    "kinetic_energy_dimension": ["energy_dimension"],
    "pressure_dimension": ["pressure_dimension"],
    "density_dimension": ["density_dimension"],
    "frequency_dimension": ["frequency_dimension"],
    "parse_dimension": ["base_dimensions"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "dimensional_analysis"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

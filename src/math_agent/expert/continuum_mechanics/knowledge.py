"""Knowledge base for the Continuum Mechanics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "continuum_mechanics": (
        "Continuum mechanics models materials as continuous media and studies deformation, stress, strain, "
        "motion, forces, and conservation laws in solids and fluids."
    ),
    "stress_tensor": (
        "The stress tensor describes internal force per unit area acting on planes through a material point."
    ),
    "strain_tensor": (
        "The strain tensor describes deformation, measuring how lengths and angles change in a continuum."
    ),
    "normal_stress": (
        "Normal stress is force per unit area acting perpendicular to a surface: sigma=F/A."
    ),
    "shear_stress": (
        "Shear stress is force per unit area acting tangentially to a surface: tau=F/A."
    ),
    "engineering_strain": (
        "Engineering strain is epsilon=(L-L0)/L0."
    ),
    "true_strain": (
        "True strain is logarithmic strain: epsilon_true=ln(L/L0)."
    ),
    "volumetric_strain": (
        "Volumetric strain is relative volume change: Delta V / V0."
    ),
    "hookes_law": (
        "In 1D linear elasticity, Hooke's law is sigma=E epsilon."
    ),
    "young_modulus": (
        "Young's modulus E is axial stress divided by axial strain in linear elasticity."
    ),
    "shear_modulus": (
        "Shear modulus G is shear stress divided by shear strain."
    ),
    "bulk_modulus": (
        "Bulk modulus K measures resistance to volumetric compression."
    ),
    "poisson_ratio": (
        "Poisson ratio is nu=-lateral strain / axial strain."
    ),
    "lame_parameters": (
        "Lame parameters lambda and mu describe isotropic linear elasticity, with mu equal to shear modulus."
    ),
    "principal_stress": (
        "Principal stresses are normal stresses on planes where shear stress is zero."
    ),
    "von_mises_stress": (
        "Von Mises stress is an equivalent stress used in ductile material yield criteria."
    ),
    "hydrostatic_pressure": (
        "Hydrostatic pressure in a fluid column is p=rho g h."
    ),
    "reynolds_number": (
        "Reynolds number Re=rho v L / mu compares inertial to viscous forces in a fluid."
    ),
    "continuity_equation": (
        "For incompressible steady flow, continuity gives A1 v1 = A2 v2."
    ),
    "strain_energy_density": (
        "For linear uniaxial elasticity, strain energy density is 1/2 sigma epsilon."
    ),
    "traction_vector": (
        "The Cauchy traction vector on a plane with normal n is t=sigma*n."
    ),
    "cauchy_stress": (
        "Cauchy stress is the true stress tensor acting on the current configuration."
    ),
    "conservation_laws": (
        "Continuum mechanics is built on conservation of mass, momentum, and energy."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["continuum_mechanics", "stress_tensor", "strain_tensor"],
    "normal_stress": ["normal_stress", "stress_tensor"],
    "shear_stress": ["shear_stress", "stress_tensor"],
    "engineering_strain": ["engineering_strain", "strain_tensor"],
    "true_strain": ["true_strain", "strain_tensor"],
    "volumetric_strain": ["volumetric_strain", "strain_tensor"],
    "hooke_stress": ["hookes_law", "young_modulus"],
    "hooke_strain": ["hookes_law", "young_modulus"],
    "young_modulus": ["young_modulus", "hookes_law"],
    "shear_modulus": ["shear_modulus"],
    "bulk_modulus": ["bulk_modulus", "volumetric_strain"],
    "poisson_ratio": ["poisson_ratio"],
    "lame_parameters": ["lame_parameters", "shear_modulus"],
    "principal_stress_2d": ["principal_stress", "stress_tensor"],
    "max_shear_stress_2d": ["principal_stress", "stress_tensor"],
    "von_mises_plane_stress": ["von_mises_stress", "principal_stress"],
    "hydrostatic_pressure": ["hydrostatic_pressure"],
    "reynolds_number": ["reynolds_number"],
    "continuity_incompressible": ["continuity_equation", "conservation_laws"],
    "strain_energy_density_linear": ["strain_energy_density", "hookes_law"],
    "traction_vector_2d": ["traction_vector", "cauchy_stress"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "continuum_mechanics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

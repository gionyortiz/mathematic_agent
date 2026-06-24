"""Knowledge base for the Elasticity Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "elasticity_theory": (
        "Elasticity theory studies reversible deformation of materials under load, relating stress, strain, "
        "material stiffness, energy storage, and stability within the elastic limit."
    ),
    "stress": (
        "Stress is internal force per unit area. Normal stress is sigma=F/A and shear stress is tau=F/A."
    ),
    "strain": (
        "Strain measures relative deformation. Normal strain is epsilon=dL/L and engineering shear strain is gamma=dx/h."
    ),
    "hooke_law": (
        "Hooke's law for uniaxial linear elasticity is sigma=E*epsilon."
    ),
    "young_modulus": (
        "Young's modulus E is the ratio of normal stress to normal strain in linear elasticity."
    ),
    "shear_modulus": (
        "Shear modulus G is the ratio of shear stress to shear strain: G=tau/gamma."
    ),
    "bulk_modulus": (
        "Bulk modulus K relates hydrostatic pressure to volumetric strain."
    ),
    "poisson_ratio": (
        "Poisson ratio is nu=-lateral strain/axial strain."
    ),
    "modulus_relationships": (
        "For isotropic linear elastic materials, E=2G(1+nu) and K=E/[3(1-2nu)]."
    ),
    "axial_deformation": (
        "A prismatic bar under axial load deforms by delta=FL/(AE)."
    ),
    "strain_energy": (
        "Linear elastic uniaxial strain energy density is u=1/2 sigma*epsilon, and axial strain energy is U=1/2 F*delta."
    ),
    "thermal_strain": (
        "Free thermal strain is epsilon_th=alpha*dT. Fully constrained thermal stress magnitude is often E*alpha*dT."
    ),
    "elastic_wave_speed": (
        "A slender rod longitudinal wave speed is approximately sqrt(E/rho); shear wave speed is sqrt(G/rho)."
    ),
    "torsion": (
        "Circular shaft torsion uses tau=Tr/J and twist angle theta=TL/(GJ)."
    ),
    "elastic_limit": (
        "A material remains elastic if stress stays below yield stress under the chosen failure criterion."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["elasticity_theory", "stress", "strain"],
    "normal_stress": ["stress"],
    "normal_strain": ["strain"],
    "young_modulus": ["young_modulus", "hooke_law"],
    "hooke_stress": ["hooke_law", "young_modulus"],
    "hooke_strain": ["hooke_law", "young_modulus"],
    "axial_deformation": ["axial_deformation", "young_modulus"],
    "shear_stress": ["stress"],
    "shear_strain": ["strain"],
    "shear_modulus": ["shear_modulus"],
    "bulk_modulus": ["bulk_modulus"],
    "volume_change_pressure": ["bulk_modulus"],
    "poisson_ratio": ["poisson_ratio"],
    "young_from_shear_poisson": ["modulus_relationships"],
    "bulk_from_young_poisson": ["modulus_relationships"],
    "shear_from_young_poisson": ["modulus_relationships"],
    "strain_energy_density": ["strain_energy"],
    "axial_strain_energy": ["strain_energy"],
    "thermal_strain": ["thermal_strain"],
    "thermal_stress_constrained": ["thermal_strain"],
    "longitudinal_wave_speed_rod": ["elastic_wave_speed"],
    "shear_wave_speed": ["elastic_wave_speed"],
    "torsion_shear_stress": ["torsion"],
    "torsion_angle": ["torsion"],
    "elastic_limit_check": ["elastic_limit"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "elasticity_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

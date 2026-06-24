"""Knowledge base for the Fracture Mechanics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "fracture_mechanics": (
        "Fracture mechanics studies cracks and crack-like flaws, using stress intensity, energy release, "
        "fracture toughness, and crack-growth laws to predict crack stability and failure."
    ),
    "crack": (
        "A crack is a sharp flaw that concentrates stress and can grow under static or cyclic loading."
    ),
    "stress_intensity_factor": (
        "The stress intensity factor K characterizes the crack-tip stress field. A common Mode I form is "
        "K=Y*sigma*sqrt(pi*a)."
    ),
    "mode_i": (
        "Mode I is opening-mode fracture, where crack faces separate normal to the crack plane."
    ),
    "mode_ii": (
        "Mode II is sliding-mode fracture, where crack faces shear in-plane."
    ),
    "mode_iii": (
        "Mode III is tearing-mode fracture, where crack faces shear out-of-plane."
    ),
    "fracture_toughness": (
        "Fracture toughness K_IC is the critical stress intensity for crack extension under specified conditions."
    ),
    "energy_release_rate": (
        "Energy release rate G is the energy available for crack growth per new crack area. In LEFM, G=K^2/E'."
    ),
    "effective_modulus": (
        "For LEFM, E'=E in plane stress and E'=E/(1-nu^2) in plane strain."
    ),
    "griffith_criterion": (
        "Griffith fracture balances elastic energy release with new surface energy in brittle fracture."
    ),
    "paris_law": (
        "Paris law models fatigue crack growth as da/dN=C(DeltaK)^m."
    ),
    "stress_ratio": (
        "The fatigue stress ratio is R=sigma_min/sigma_max."
    ),
    "plastic_zone": (
        "Irwin plastic-zone estimates approximate the small yielded region near a crack tip."
    ),
    "small_scale_yielding": (
        "Small-scale yielding assumes the plastic zone is small compared with crack size and structural dimensions."
    ),
    "mixed_mode_fracture": (
        "Mixed-mode fracture combines Mode I, Mode II, and Mode III crack-tip driving forces."
    ),
    "geometry_factor": (
        "The geometry factor Y corrects stress intensity for crack and specimen geometry."
    ),
    "j_integral": (
        "The J-integral is a nonlinear fracture parameter; in linear elastic fracture mechanics, J=G=K^2/E'."
    ),
    "critical_crack_size": (
        "Critical crack size follows by solving K_IC=Y*sigma*sqrt(pi*a) for a."
    ),
    "critical_stress": (
        "Critical stress follows by solving K_IC=Y*sigma*sqrt(pi*a) for sigma."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["fracture_mechanics", "stress_intensity_factor", "fracture_toughness"],
    "mode_i_stress_intensity": ["stress_intensity_factor", "mode_i", "geometry_factor"],
    "delta_k": ["stress_intensity_factor", "paris_law"],
    "fracture_check": ["fracture_toughness", "stress_intensity_factor"],
    "fracture_safety_factor": ["fracture_toughness"],
    "critical_crack_length": ["critical_crack_size", "fracture_toughness"],
    "critical_stress": ["critical_stress", "fracture_toughness"],
    "effective_modulus": ["effective_modulus"],
    "energy_release_rate": ["energy_release_rate", "effective_modulus"],
    "k_from_energy_release_rate": ["energy_release_rate", "stress_intensity_factor"],
    "fracture_toughness_from_stress": ["fracture_toughness", "stress_intensity_factor"],
    "griffith_stress": ["griffith_criterion"],
    "paris_increment": ["paris_law"],
    "paris_cycles": ["paris_law"],
    "r_ratio": ["stress_ratio", "paris_law"],
    "mixed_mode_equivalent_k": ["mixed_mode_fracture"],
    "plastic_zone_size": ["plastic_zone"],
    "small_scale_yielding_check": ["small_scale_yielding", "plastic_zone"],
    "edge_crack_correction": ["geometry_factor"],
    "j_integral_from_k": ["j_integral", "energy_release_rate"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "fracture_mechanics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

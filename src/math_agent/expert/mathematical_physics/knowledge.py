"""Knowledge base for mathematical physics expert module."""

KNOWLEDGE = {
    "newtons_second_law": (
        "Newton's Second Law: F = ma, where F is force (N), m is mass (kg), a is acceleration (m/s²)"
    ),
    "kinetic_energy": (
        "Kinetic Energy: KE = (1/2) * m * v^2, where m is mass (kg), v is velocity (m/s)"
    ),
    "potential_energy_gravity": (
        "Gravitational Potential Energy: PE = m * g * h, where m is mass (kg), g is gravity (9.8 m/s²), h is height (m)"
    ),
    "work_energy": (
        "Work-Energy Theorem: W = F * d * cos(θ), where F is force (N), d is distance (m), θ is angle between force and displacement"
    ),
    "power_physics": (
        "Power: P = W / t, where W is work (J), t is time (s); measured in Watts (W)"
    ),
    "momentum": (
        "Momentum: p = m * v, where m is mass (kg), v is velocity (m/s); conserved in isolated systems"
    ),
    "gravitational_force": (
        "Gravitational Force: F = G * (m1 * m2) / r^2, where G = 6.674e-11 N⋅m²/kg², m1 and m2 are masses (kg), r is distance (m)"
    ),
    "coulomb_law": (
        "Coulomb's Law: F = k * |q1 * q2| / r^2, where k = 8.9875e9 N⋅m²/C², q1 and q2 are charges (C), r is distance (m)"
    ),
    "electric_field": (
        "Electric Field: E = F / q, where F is force (N), q is charge (C); or E = k * Q / r^2 for point charge"
    ),
    "magnetic_force": (
        "Magnetic Force on moving charge: F = q * v * B * sin(θ), where q is charge (C), v is velocity (m/s), B is magnetic field (T), θ is angle"
    ),
    "wave_speed": (
        "Wave Speed: v = f * λ, where v is velocity (m/s), f is frequency (Hz), λ is wavelength (m)"
    ),
    "doppler_effect": (
        "Doppler Effect: f' = f * (v_observer ± v_source) / (v_sound), where positive when moving toward, negative when moving away"
    ),
    "thermodynamics_first_law": (
        "First Law of Thermodynamics: ΔU = Q - W, where ΔU is change in internal energy (J), Q is heat (J), W is work (J)"
    ),
    "entropy_change": (
        "Entropy Change: ΔS = Q / T, where ΔS is entropy change (J/K), Q is heat (J), T is temperature (K)"
    ),
    "ideal_gas_law": (
        "Ideal Gas Law: PV = nRT, where P is pressure (Pa), V is volume (m³), n is moles (mol), R = 8.314 J/(mol·K), T is temperature (K)"
    ),
    "de_broglie_wavelength": (
        "De Broglie Wavelength: λ = h / p, where h = 6.626e-34 J·s (Planck's constant), p is momentum (kg·m/s)"
    ),
    "photon_energy": (
        "Photon Energy: E = h * f, where h = 6.626e-34 J·s, f is frequency (Hz)"
    ),
    "mass_energy_equivalence": (
        "Mass-Energy Equivalence: E = m * c^2, where m is mass (kg), c = 3e8 m/s (speed of light)"
    ),
    "snell_law": (
        "Snell's Law: n1 * sin(θ1) = n2 * sin(θ2), where n1 and n2 are refractive indices, θ1 and θ2 are incident and refraction angles"
    ),
    "simple_harmonic_motion_period": (
        "Simple Harmonic Motion Period: T = 2π * sqrt(m / k), where m is mass (kg), k is spring constant (N/m)"
    ),
}

RELATED = {
    "mechanics": [
        "newtons_second_law",
        "kinetic_energy",
        "potential_energy_gravity",
        "work_energy",
        "power_physics",
        "momentum",
        "simple_harmonic_motion_period",
    ],
    "gravity": [
        "gravitational_force",
        "potential_energy_gravity",
        "momentum",
    ],
    "electromagnetism": [
        "coulomb_law",
        "electric_field",
        "magnetic_force",
    ],
    "waves": [
        "wave_speed",
        "doppler_effect",
        "de_broglie_wavelength",
        "snell_law",
    ],
    "thermodynamics": [
        "thermodynamics_first_law",
        "entropy_change",
        "ideal_gas_law",
    ],
    "quantum": [
        "de_broglie_wavelength",
        "photon_energy",
    ],
    "relativity": [
        "mass_energy_equivalence",
    ],
    "optics": [
        "snell_law",
        "wave_speed",
    ],
}


def notes_for(kind: str) -> str:
    """Return relevant notes or hints for a specific problem kind."""
    notes_map = {
        "newtons_second_law_solve": "Use F = ma to find force, acceleration, or mass",
        "kinetic_energy_solve": "Calculate kinetic energy using KE = 0.5 * m * v^2",
        "potential_energy_gravity_solve": "Use PE = mgh for gravitational potential energy",
        "work_energy_solve": "Calculate work as W = F * d * cos(θ); use dot product for force and displacement",
        "power_physics_solve": "Power is work divided by time: P = W / t",
        "momentum_solve": "Calculate momentum as p = m * v",
        "gravitational_force_solve": "Apply Newton's law of universal gravitation",
        "coulomb_law_solve": "Calculate electrostatic force between two charges",
        "electric_field_solve": "Find electric field from force and charge, or use point charge formula",
        "magnetic_force_solve": "Use F = qvB sin(θ) for force on moving charge",
        "wave_speed_solve": "Relate wave speed, frequency, and wavelength using v = f * λ",
        "doppler_effect_solve": "Calculate frequency shift based on relative motion",
        "thermodynamics_first_law_solve": "Apply conservation of energy to thermodynamic systems",
        "entropy_change_solve": "Calculate entropy change as Q / T for reversible processes",
        "ideal_gas_law_solve": "Use PV = nRT to relate pressure, volume, temperature, and moles",
        "de_broglie_wavelength_solve": "Calculate wavelength from momentum using λ = h / p",
        "photon_energy_solve": "Calculate photon energy from frequency using E = h * f",
        "mass_energy_equivalence_solve": "Use Einstein's E = mc² for mass-energy conversion",
        "snell_law_solve": "Apply Snell's law for refraction at interfaces",
        "simple_harmonic_motion_period_solve": "Calculate SHM period using T = 2π√(m/k)",
    }
    return notes_map.get(kind, "")

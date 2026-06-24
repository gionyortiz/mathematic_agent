"""Knowledge base for the Electromagnetism Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "electromagnetism_mathematics": (
        "Electromagnetism mathematics studies electric and magnetic fields, forces, potentials, circuits, "
        "induction, electromagnetic waves, energy flow, and Maxwell-equation relationships."
    ),
    "electromagnetism": "Electromagnetism is the physics of electric charges, electric fields, magnetic fields, currents, and radiation.",
    "coulomb_law": "Coulomb's law gives the force magnitude between point charges: F=k|q1q2|/r^2.",
    "electric_field": "The electric field is force per unit charge. For a point charge in vacuum, E=kq/r^2.",
    "electric_potential": "Electric potential is potential energy per unit charge. For a point charge, V=kq/r.",
    "electric_potential_energy": "Electric potential energy between two point charges is U=kq1q2/r.",
    "capacitance": "Capacitance relates charge and voltage by C=Q/V.",
    "capacitor_energy": "A capacitor stores energy U=1/2 C V^2.",
    "parallel_plate_capacitor": "An ideal parallel-plate capacitor has C=eps0*eps_r*A/d.",
    "ohms_law": "Ohm's law relates voltage, current, and resistance: V=IR.",
    "electric_power": "Electric power is P=VI, also P=I^2 R or P=V^2/R for resistive loads.",
    "resistance": "A uniform conductor has resistance R=rho*L/A.",
    "series_resistance": "Series resistances add: Req=R1+R2+...",
    "parallel_resistance": "Parallel resistances combine by 1/Req=sum 1/Ri.",
    "magnetic_force": "A moving charge in a magnetic field experiences force magnitude F=|q|vBsin(theta).",
    "lorentz_force": "The Lorentz force is F=q(E+v x B).",
    "magnetic_field": "Magnetic fields are produced by currents and changing electric fields.",
    "wire_magnetic_field": "A long straight wire produces B=mu0*I/(2*pi*r).",
    "solenoid_magnetic_field": "An ideal long solenoid produces B=mu0*(N/L)*I.",
    "magnetic_flux": "Magnetic flux through a flat area is Phi=B*A*cos(theta).",
    "faraday_law": "Faraday's law gives induced EMF as emf=-N dPhi/dt.",
    "inductance": "An inductor follows V=L dI/dt and stores energy U=1/2 L I^2.",
    "electromagnetic_wave": "Electromagnetic waves in vacuum travel at c=1/sqrt(eps0*mu0). In a medium, v=c/sqrt(eps_r*mu_r).",
    "wavelength_frequency": "For electromagnetic waves in vacuum, wavelength and frequency satisfy lambda=c/f.",
    "photon_energy": "Photon energy is E=hf.",
    "field_energy_density": "Electric field energy density is uE=1/2 eps0 E^2 and magnetic field energy density is uB=B^2/(2 mu0).",
    "poynting_vector": "The Poynting vector describes electromagnetic energy flux: S=(1/mu0)E x B in vacuum.",
    "maxwell_equations": "Maxwell's equations relate electric fields, magnetic fields, charge density, and current density.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["electromagnetism_mathematics", "coulomb_law", "maxwell_equations"],
    "coulomb_force": ["coulomb_law"],
    "electric_field_point_charge": ["electric_field", "coulomb_law"],
    "electric_potential_point_charge": ["electric_potential"],
    "electric_potential_energy": ["electric_potential_energy"],
    "capacitance_from_charge_voltage": ["capacitance"],
    "capacitor_energy": ["capacitor_energy"],
    "parallel_plate_capacitance": ["parallel_plate_capacitor", "capacitance"],
    "ohms_law_voltage": ["ohms_law"],
    "ohms_law_current": ["ohms_law"],
    "ohms_law_resistance": ["ohms_law"],
    "electric_power": ["electric_power"],
    "resistance_from_resistivity": ["resistance"],
    "series_resistance": ["series_resistance"],
    "parallel_resistance": ["parallel_resistance"],
    "magnetic_force_magnitude": ["magnetic_force"],
    "lorentz_force_vector": ["lorentz_force", "magnetic_force"],
    "wire_magnetic_field": ["wire_magnetic_field", "magnetic_field"],
    "solenoid_magnetic_field": ["solenoid_magnetic_field", "magnetic_field"],
    "magnetic_flux": ["magnetic_flux"],
    "faraday_emf": ["faraday_law", "magnetic_flux"],
    "inductor_voltage": ["inductance"],
    "inductor_energy": ["inductance"],
    "wave_speed_medium": ["electromagnetic_wave"],
    "wavelength_from_frequency": ["wavelength_frequency", "electromagnetic_wave"],
    "photon_energy": ["photon_energy"],
    "electric_energy_density": ["field_energy_density"],
    "magnetic_energy_density": ["field_energy_density"],
    "poynting_magnitude": ["poynting_vector"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "electromagnetism_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

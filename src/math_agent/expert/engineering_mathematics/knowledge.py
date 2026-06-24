"""Knowledge base for the Engineering Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "engineering_mathematics": (
        "Engineering mathematics applies mathematical methods to practical engineering design, analysis, "
        "simulation, measurement, verification, and optimization."
    ),
    "vectors": (
        "Vectors represent quantities with magnitude and direction, such as force, velocity, and moment arms."
    ),
    "forces": (
        "Forces can be summed componentwise to compute a resultant force."
    ),
    "moments": (
        "A moment or torque measures rotational effect. Vector torque is tau=r×F, and magnitude is Fr sin(theta)."
    ),
    "static_equilibrium": (
        "Static equilibrium requires net force and net moment to be zero."
    ),
    "stress": (
        "Normal stress is force divided by area: sigma=F/A."
    ),
    "strain": (
        "Normal strain is deformation divided by original length: epsilon=deltaL/L."
    ),
    "safety_factor": (
        "Safety factor is allowable strength divided by applied stress or load."
    ),
    "beam_bending": (
        "Beam bending stress is sigma=Mc/I for linear elastic bending."
    ),
    "pressure": (
        "Pressure is force per unit area: P=F/A."
    ),
    "density": (
        "Density is mass per unit volume: rho=m/V."
    ),
    "flow_rate": (
        "Volumetric flow rate is Q=Av for average velocity v across area A."
    ),
    "reynolds_number": (
        "Reynolds number Re=rho*v*L/mu compares inertial and viscous effects in fluid flow."
    ),
    "conduction_heat_transfer": (
        "One-dimensional steady conduction can be estimated by q=kA deltaT / L."
    ),
    "convection_heat_transfer": (
        "Convective heat transfer can be estimated by q=hA deltaT."
    ),
    "thermal_resistance": (
        "Thermal resistance for conduction is L/(kA), and for convection is 1/(hA)."
    ),
    "ohms_law": (
        "Ohm's law relates voltage, current, and resistance: V=IR."
    ),
    "electric_power": (
        "Electrical power is P=VI."
    ),
    "linear_interpolation": (
        "Linear interpolation estimates y between two points using a straight-line relationship."
    ),
    "percent_error": (
        "Percent error is |measured-true|/|true| times 100."
    ),
    "root_mean_square": (
        "RMS is sqrt(mean(x^2)) and is useful for effective magnitudes."
    ),
    "numerical_derivative": (
        "A first finite-difference derivative can be approximated by (y1-y0)/dx."
    ),
    "trapezoidal_integration": (
        "The trapezoidal rule approximates an integral by summing trapezoid areas between data points."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["engineering_mathematics", "vectors", "static_equilibrium"],
    "vector_magnitude": ["vectors"],
    "dot_product": ["vectors"],
    "cross_product": ["vectors", "moments"],
    "resultant_force": ["forces", "vectors"],
    "moment_from_force_distance": ["moments"],
    "torque_vector": ["moments", "vectors"],
    "static_equilibrium_check": ["static_equilibrium", "forces", "moments"],
    "normal_stress": ["stress"],
    "normal_strain": ["strain"],
    "safety_factor": ["safety_factor"],
    "beam_bending_stress": ["beam_bending", "stress"],
    "pressure": ["pressure"],
    "density": ["density"],
    "flow_rate": ["flow_rate"],
    "reynolds_number": ["reynolds_number"],
    "conduction_heat_rate": ["conduction_heat_transfer"],
    "convection_heat_rate": ["convection_heat_transfer"],
    "thermal_resistance_conduction": ["thermal_resistance", "conduction_heat_transfer"],
    "thermal_resistance_convection": ["thermal_resistance", "convection_heat_transfer"],
    "ohms_law_voltage": ["ohms_law"],
    "electric_power": ["electric_power"],
    "linear_interpolation": ["linear_interpolation"],
    "percent_error": ["percent_error"],
    "root_mean_square": ["root_mean_square"],
    "numerical_derivative_first": ["numerical_derivative"],
    "trapezoidal_integration": ["trapezoidal_integration"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "engineering_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
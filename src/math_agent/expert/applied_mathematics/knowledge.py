"""Knowledge base for the Applied Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "applied_mathematics": (
        "Applied mathematics uses mathematical methods to solve real-world problems "
        "in engineering, physics, finance, biology, computing, optimization, and modeling."
    ),
    "mathematical_modeling": (
        "Mathematical modeling turns real systems into equations, variables, assumptions, "
        "constraints, and outputs that can be computed and tested."
    ),
    "linear_model": ("A linear model has form y = mx + b, where m is slope and b is intercept."),
    "proportional_model": (
        "A proportional model has form y = kx, where k is a constant of proportionality."
    ),
    "exponential_growth": ("Continuous exponential growth has form P(t)=P0 e^(rt)."),
    "exponential_decay": ("Continuous exponential decay has form P(t)=P0 e^(-rt)."),
    "compound_interest": ("Compound interest has form A=P(1+r/n)^(nt)."),
    "optimization": ("Optimization finds the best value of an objective subject to constraints."),
    "dimensional_analysis": (
        "Dimensional analysis checks whether equations are physically consistent by comparing units."
    ),
    "safety_factor": ("Safety factor is capacity or strength divided by applied load."),
    "force": ("Newton's second law states F = ma."),
    "work": ("Work is force times distance when force is aligned with motion: W = Fd."),
    "power": ("Power is work or energy per unit time: P = W/t."),
    "kinetic_energy": ("Kinetic energy is KE = 1/2 mv^2."),
    "potential_energy": ("Gravitational potential energy is PE = mgh."),
    "density": ("Density is mass per unit volume: rho = m/V."),
    "heat_transfer": ("One-dimensional conduction heat transfer rate is approximately Qdot = kA deltaT/L."),
    "flow_rate": ("Volumetric flow rate is Q = A v."),
    "percent_error": ("Percent error is |measured - actual| / |actual| * 100%."),
    "error_propagation": (
        "For a product z=ab, relative uncertainty is approximately "
        "sqrt((da/a)^2 + (db/b)^2)."
    ),
}

RELATED: dict[str, list[str]] = {
    "linear_model": ["linear_model", "mathematical_modeling"],
    "proportional_model": ["proportional_model", "mathematical_modeling"],
    "exponential_growth": ["exponential_growth", "mathematical_modeling"],
    "exponential_decay": ["exponential_decay", "mathematical_modeling"],
    "compound_interest": ["compound_interest"],
    "safety_factor": ["safety_factor", "dimensional_analysis"],
    "force": ["force"],
    "work": ["work", "force"],
    "power": ["power", "work"],
    "kinetic_energy": ["kinetic_energy"],
    "potential_energy": ["potential_energy"],
    "density": ["density"],
    "conduction_heat_transfer": ["heat_transfer", "dimensional_analysis"],
    "flow_rate": ["flow_rate"],
    "percent_error": ["percent_error", "error_propagation"],
    "error_propagation_product": ["error_propagation", "percent_error"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "applied_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

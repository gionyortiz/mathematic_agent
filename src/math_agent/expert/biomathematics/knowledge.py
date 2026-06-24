"""Knowledge base for the Biomathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "biomathematics": (
        "Biomathematics applies mathematical models to biological systems, including population growth, "
        "epidemiology, ecology, enzyme kinetics, biological decay, and physiological dynamics."
    ),
    "mathematical_biology": (
        "Mathematical biology uses equations, statistics, and simulations to study living systems."
    ),
    "exponential_growth": ("Exponential growth models unrestricted growth as N(t)=N0e^(rt)."),
    "logistic_growth": (
        "Logistic growth models limited growth with carrying capacity: N(t)=K/(1+((K-N0)/N0)e^(-rt))."
    ),
    "carrying_capacity": (
        "Carrying capacity is the maximum population an environment can support in a logistic model."
    ),
    "doubling_time": ("For exponential growth rate r, doubling time is ln(2)/r."),
    "half_life": ("For exponential decay rate lambda, half-life is ln(2)/lambda."),
    "birth_death_model": ("A birth-death model approximates net population change as dN/dt=(b-d)N."),
    "sir_model": ("The SIR model divides a population into susceptible, infected, and recovered groups."),
    "basic_reproduction_number": (
        "In a simple SIR model, R0=beta/gamma. If R0>1, infections can initially grow."
    ),
    "herd_immunity": ("The herd immunity threshold is approximately 1-1/R0 when R0>1."),
    "predator_prey_model": (
        "Predator-prey models describe interacting populations, often using Lotka-Volterra equations."
    ),
    "lotka_volterra": (
        "The Lotka-Volterra nonzero equilibrium is prey=gamma/delta and predator=alpha/beta."
    ),
    "michaelis_menten": ("Michaelis-Menten enzyme kinetics uses v=Vmax*S/(Km+S)."),
    "enzyme_kinetics": (
        "Enzyme kinetics models reaction rates as functions of substrate concentration and enzyme parameters."
    ),
    "drug_concentration_decay": ("Drug concentration with half-life follows C(t)=C0(1/2)^(t/T_half)."),
    "tumor_growth": (
        "Tumor growth can be approximated by exponential or logistic models, depending on assumptions."
    ),
    "population_density": ("Population density is population divided by area."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["biomathematics", "mathematical_biology"],
    "exponential_growth": ["exponential_growth"],
    "logistic_growth": ["logistic_growth", "carrying_capacity"],
    "doubling_time": ["doubling_time", "exponential_growth"],
    "half_life_from_decay_rate": ["half_life"],
    "birth_death_growth": ["birth_death_model"],
    "sir_r0": ["sir_model", "basic_reproduction_number"],
    "herd_immunity_threshold": ["herd_immunity", "basic_reproduction_number"],
    "sir_one_step": ["sir_model"],
    "lotka_volterra_equilibrium": ["lotka_volterra", "predator_prey_model"],
    "michaelis_menten_rate": ["michaelis_menten", "enzyme_kinetics"],
    "drug_concentration_half_life": ["drug_concentration_decay", "half_life"],
    "tumor_exponential_growth": ["tumor_growth", "exponential_growth"],
    "population_density": ["population_density"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "biomathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

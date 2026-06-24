"""Knowledge base for the Mathematical Biology Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "mathematical_biology": "Mathematical biology uses equations and dynamical systems to model biological processes.",
    "logistic_growth_next": "Logistic growth update: N_{t+1} = N_t + r*N_t*(1 - N_t/K).",
    "logistic_growth_derivative": "Continuous logistic derivative: dN/dt = r*N*(1 - N/K).",
    "basic_reproduction_number": "For simple SIR form, R0 = beta/gamma when gamma > 0.",
    "herd_immunity_threshold": "Herd immunity threshold in simple model: h = 1 - 1/R0 for R0 > 0.",
    "sir_one_step_euler": "Euler SIR step: S' = S - beta*S*I*dt, I' = I + (beta*S*I - gamma*I)*dt, R' = R + gamma*I*dt.",
    "michaelis_menten_velocity": "Michaelis-Menten rate: v = Vmax*S/(Km + S) for Km+S > 0.",
    "doubling_time_exponential": "Exponential doubling time: T_d = ln(2)/r for r > 0.",
    "hardy_weinberg_genotype": "Hardy-Weinberg frequencies for allele p: (p^2, 2p(1-p), (1-p)^2).",
    "predator_prey_equilibrium_lv": "Lotka-Volterra nontrivial equilibrium: prey*=gamma/delta, predator*=alpha/beta.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["mathematical_biology"],
    "logistic_growth_next": ["logistic_growth_next"],
    "logistic_growth_derivative": ["logistic_growth_derivative"],
    "basic_reproduction_number": ["basic_reproduction_number"],
    "herd_immunity_threshold": ["herd_immunity_threshold"],
    "sir_one_step_euler": ["sir_one_step_euler"],
    "michaelis_menten_velocity": ["michaelis_menten_velocity"],
    "doubling_time_exponential": ["doubling_time_exponential"],
    "hardy_weinberg_genotype": ["hardy_weinberg_genotype"],
    "predator_prey_equilibrium_lv": ["predator_prey_equilibrium_lv"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "mathematical_biology"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

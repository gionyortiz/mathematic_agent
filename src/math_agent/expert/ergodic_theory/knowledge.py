"""Knowledge base for the Ergodic Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "ergodic_theory": (
        "Ergodic theory studies measure-preserving dynamical systems and the relationship between "
        "time averages along orbits and space averages over invariant measures."
    ),
    "measure_preserving": (
        "A transformation T is measure-preserving if the measure of a set equals the measure of its preimage under T."
    ),
    "invariant_measure": (
        "An invariant measure is a measure that remains unchanged under the dynamics."
    ),
    "ergodicity": (
        "A measure-preserving system is ergodic if every invariant set has measure zero or full measure."
    ),
    "time_average": (
        "A time average averages an observable along the orbit of a single initial point."
    ),
    "space_average": (
        "A space average integrates an observable over the whole space with respect to an invariant measure."
    ),
    "birkhoff_ergodic_theorem": (
        "Birkhoff's ergodic theorem states that time averages converge almost everywhere for integrable observables; "
        "in ergodic systems the limit equals the space average."
    ),
    "poincare_recurrence": (
        "Poincare recurrence says that in finite-measure measure-preserving systems, almost every point returns "
        "arbitrarily close to its starting region."
    ),
    "mixing": (
        "Mixing is a stronger property than ergodicity: images of sets become asymptotically independent."
    ),
    "circle_rotation": (
        "Circle rotation T(x)=x+alpha mod 1 is ergodic with respect to Lebesgue measure when alpha is irrational."
    ),
    "symbolic_dynamics": (
        "Symbolic dynamics studies sequences of symbols under the shift map."
    ),
    "markov_shift": (
        "A Markov shift is a symbolic dynamical system constrained by transition probabilities or adjacency rules."
    ),
    "entropy": (
        "Entropy measures average information production or orbit complexity in a dynamical system."
    ),
    "bernoulli_shift": (
        "A Bernoulli shift is a symbolic shift with independent identically distributed symbols."
    ),
    "kolmogorov_sinai_entropy": (
        "Kolmogorov-Sinai entropy generalizes Shannon entropy to measure-preserving dynamical systems."
    ),
    "lyapunov_exponent": (
        "A Lyapunov exponent measures average exponential growth rate of infinitesimal perturbations."
    ),
    "invariant_density": (
        "An invariant density is a probability density that remains unchanged under the transfer/Perron-Frobenius operator."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["ergodic_theory", "measure_preserving", "birkhoff_ergodic_theorem"],
    "time_average": ["time_average", "birkhoff_ergodic_theorem"],
    "space_average": ["space_average", "invariant_measure"],
    "birkhoff_average_map": ["time_average", "birkhoff_ergodic_theorem"],
    "orbit_mod_map": ["symbolic_dynamics", "time_average"],
    "circle_rotation_orbit": ["circle_rotation"],
    "circle_rotation_classify": ["circle_rotation", "ergodicity"],
    "finite_invariant_distribution_check": ["invariant_measure", "markov_shift"],
    "stationary_two_state": ["invariant_measure", "markov_shift"],
    "markov_ergodic_two_state": ["ergodicity", "markov_shift"],
    "markov_mixing_two_state": ["mixing", "markov_shift"],
    "finite_recurrence_check": ["poincare_recurrence"],
    "shannon_entropy": ["entropy"],
    "bernoulli_shift_entropy": ["bernoulli_shift", "kolmogorov_sinai_entropy"],
    "symbolic_shift_count": ["symbolic_dynamics", "entropy"],
    "lyapunov_average_map": ["lyapunov_exponent"],
    "uniform_invariant_density": ["invariant_density", "invariant_measure"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "ergodic_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
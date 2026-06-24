"""Knowledge base for the Leapfrog Integration Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "leapfrog_integration": (
        "Leapfrog integration is a second-order symplectic method that interleaves position and velocity updates, "
        "preserving long-term qualitative behavior in Hamiltonian systems."
    ),
    "kdk": "Kick-Drift-Kick updates velocity half-steps around a full position drift.",
    "dkd": "Drift-Kick-Drift updates position half-steps around a full velocity kick.",
    "symplectic": "Symplectic methods approximately preserve phase-space volume and bounded energy error.",
    "stability": "For harmonic motion, leapfrog is linearly stable for |omega*dt| <= 2.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["leapfrog_integration"],
    "kdk_step_constant_acc": ["kdk", "symplectic"],
    "dkd_step_constant_acc": ["dkd", "symplectic"],
    "harmonic_acceleration": ["leapfrog_integration"],
    "harmonic_kdk_step": ["kdk", "stability"],
    "harmonic_energy": ["leapfrog_integration"],
    "harmonic_simulation": ["leapfrog_integration", "stability"],
    "stability_condition": ["stability"],
    "phase_space_det": ["symplectic"],
    "energy_drift": ["symplectic"],
    "half_step_velocity": ["kdk"],
    "midpoint_velocity": ["kdk"],
    "steps_for_duration": ["leapfrog_integration"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "leapfrog_integration"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

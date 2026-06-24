"""Knowledge base for the Lattice-Based Cryptography Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "lattice_based_cryptography": (
        "Lattice-based cryptography builds primitives from computational hardness in Euclidean lattices, "
        "including Learning With Errors and ring/module variants."
    ),
    "lwe": "LWE encrypts using noisy linear equations modulo q.",
    "rlwe": "RLWE works over polynomial rings with error terms for efficiency.",
    "modular_arithmetic": "Most operations are performed modulo q with centered representatives when needed.",
    "ntt": "NTT-friendly primes satisfy q = k * 2n + 1 for power-of-two ring degree n.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["lattice_based_cryptography"],
    "mod_reduce": ["modular_arithmetic"],
    "centered_mod": ["modular_arithmetic"],
    "vector_add_mod": ["modular_arithmetic"],
    "dot_mod": ["modular_arithmetic"],
    "hamming_weight": ["modular_arithmetic"],
    "gaussian_variance": ["lwe"],
    "ntt_prime_check": ["ntt"],
    "poly_cyclic_mul_mod": ["rlwe", "modular_arithmetic"],
    "lwe_sample": ["lwe"],
    "lwe_decrypt": ["lwe"],
    "security_ratio": ["lwe"],
    "ring_rotate": ["rlwe"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "lattice_based_cryptography"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

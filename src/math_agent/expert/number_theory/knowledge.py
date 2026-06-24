"""Knowledge base for number theory experts."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "gcd": "The gcd(a, b) is the largest integer dividing both a and b.",
    "lcm": "The least common multiple satisfies lcm(a, b) = |ab| / gcd(a, b).",
    "prime": "A prime has exactly two positive divisors: 1 and itself.",
    "factorization": "Every integer greater than 1 has a unique prime factorization.",
    "modular_arithmetic": "In modulo m arithmetic, numbers wrap around after m.",
    "mod_inverse": "a^-1 mod m exists iff gcd(a, m) = 1.",
    "pow_mod": "Modular exponentiation computes (a^b) mod m efficiently.",
}

RELEVANCE: dict[str, list[str]] = {
    "gcd": ["gcd"],
    "lcm": ["lcm", "gcd"],
    "is_prime": ["prime"],
    "next_prime": ["prime"],
    "factorize": ["factorization", "prime"],
    "primes_up_to": ["prime"],
    "mod_pow": ["modular_arithmetic", "pow_mod"],
    "mod_inverse": ["modular_arithmetic", "mod_inverse", "gcd"],
}


def notes_for(kind: str) -> list[str]:
    """Return knowledge notes relevant to the problem kind."""
    return [KNOWLEDGE[key] for key in RELEVANCE.get(kind, []) if key in KNOWLEDGE]

"""Number theory: primes, gcd/lcm, modular arithmetic — foundation for RSA."""

from __future__ import annotations

import math
import secrets
from typing import Dict, List

import sympy as sp


class NumberTheory:
    """Integer-focused operations."""

    def gcd(self, a: int, b: int) -> int:
        return math.gcd(a, b)

    def lcm(self, a: int, b: int) -> int:
        return math.lcm(a, b)

    def mod_pow(self, base: int, exponent: int, modulus: int) -> int:
        """Fast modular exponentiation."""
        return pow(base, exponent, modulus)

    def mod_inverse(self, a: int, modulus: int) -> int:
        """Modular multiplicative inverse of a mod modulus."""
        return pow(a, -1, modulus)

    def is_prime(self, n: int) -> bool:
        return bool(sp.isprime(n))

    def next_prime(self, n: int) -> int:
        return int(sp.nextprime(n))

    def factorize(self, n: int) -> Dict[int, int]:
        """Return prime factorization as {prime: exponent}."""
        return {int(p): int(e) for p, e in sp.factorint(n).items()}

    def primes_up_to(self, n: int) -> List[int]:
        return list(sp.primerange(2, n + 1))

    def random_prime(self, bits: int) -> int:
        """Generate a random prime with the given bit length (for cryptography)."""
        if bits < 2:
            raise ValueError("bits must be >= 2")
        lower = 1 << (bits - 1)
        upper = (1 << bits) - 1
        candidate = secrets.randbelow(upper - lower + 1) + lower
        return int(sp.nextprime(candidate))

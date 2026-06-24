"""Knowledge base for the Computational Number Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "computational_number_theory": (
        "Computational number theory studies algorithms for integer arithmetic, modular arithmetic, "
        "primality testing, factorization, congruences, cryptographic number theory, and finite arithmetic."
    ),
    "euclidean_algorithm": (
        "The Euclidean algorithm computes gcd(a,b) by repeated division remainders."
    ),
    "extended_euclidean_algorithm": (
        "The extended Euclidean algorithm finds gcd(a,b) and coefficients x,y such that ax+by=gcd(a,b)."
    ),
    "lcm": (
        "The least common multiple satisfies lcm(a,b)=|ab|/gcd(a,b) for nonzero integers."
    ),
    "modular_arithmetic": (
        "Modular arithmetic works with residues modulo m, where numbers equivalent mod m differ by a multiple of m."
    ),
    "modular_exponentiation": (
        "Modular exponentiation computes base^exponent mod modulus efficiently, often by repeated squaring."
    ),
    "modular_inverse": (
        "The modular inverse of a modulo m is x such that ax=1 mod m. It exists iff gcd(a,m)=1."
    ),
    "primality_testing": (
        "Primality testing determines whether an integer has exactly two positive divisors."
    ),
    "integer_factorization": (
        "Integer factorization decomposes an integer into prime powers."
    ),
    "euler_phi": (
        "Euler's totient phi(n) counts integers 1<=k<=n that are coprime to n."
    ),
    "carmichael_lambda": (
        "Carmichael's lambda function gives the exponent of the multiplicative group modulo n."
    ),
    "chinese_remainder_theorem": (
        "The Chinese remainder theorem combines compatible congruences into one congruence modulo the lcm or product of moduli."
    ),
    "quadratic_residue": (
        "a is a quadratic residue modulo p if x^2=a mod p has a solution."
    ),
    "legendre_symbol": (
        "The Legendre symbol indicates whether a is a quadratic residue modulo an odd prime p."
    ),
    "primitive_root": (
        "A primitive root modulo prime p generates all nonzero residues by powers."
    ),
    "discrete_logarithm": (
        "The discrete logarithm asks for x such that g^x=h mod m."
    ),
    "rsa_number_theory": (
        "RSA uses n=pq, phi(n)=(p-1)(q-1), public exponent e, and private exponent d=e^-1 mod phi(n)."
    ),
    "fermat_little_theorem": (
        "Fermat's little theorem says a^(p-1)=1 mod p when p is prime and gcd(a,p)=1."
    ),
    "linear_congruence": (
        "A linear congruence ax=b mod m has solutions iff gcd(a,m) divides b."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["computational_number_theory", "modular_arithmetic", "primality_testing"],
    "gcd": ["euclidean_algorithm"],
    "extended_gcd": ["extended_euclidean_algorithm"],
    "lcm": ["lcm", "euclidean_algorithm"],
    "mod_add": ["modular_arithmetic"],
    "mod_multiply": ["modular_arithmetic"],
    "mod_power": ["modular_exponentiation"],
    "mod_inverse": ["modular_inverse", "extended_euclidean_algorithm"],
    "is_prime": ["primality_testing"],
    "next_prime": ["primality_testing"],
    "factorization": ["integer_factorization"],
    "euler_phi": ["euler_phi", "integer_factorization"],
    "carmichael_lambda": ["carmichael_lambda", "integer_factorization"],
    "chinese_remainder": ["chinese_remainder_theorem"],
    "quadratic_residue_check": ["quadratic_residue"],
    "legendre_symbol": ["legendre_symbol", "quadratic_residue"],
    "primitive_root_check": ["primitive_root"],
    "discrete_log_bruteforce": ["discrete_logarithm"],
    "rsa_key_math": ["rsa_number_theory", "modular_inverse"],
    "rsa_encrypt": ["rsa_number_theory", "modular_exponentiation"],
    "rsa_decrypt": ["rsa_number_theory", "modular_exponentiation"],
    "fermat_check": ["fermat_little_theorem"],
    "linear_congruence": ["linear_congruence", "modular_inverse"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "computational_number_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Elementary Number Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "elementary_number_theory": (
        "Elementary number theory studies integers, divisibility, primes, gcd, lcm, congruences, "
        "modular arithmetic, and foundational properties of whole numbers."
    ),
    "divisibility": (
        "An integer b divides a if there is an integer k such that a=bk, equivalently a mod b = 0."
    ),
    "greatest_common_divisor": (
        "The greatest common divisor gcd(a,b) is the largest positive integer dividing both a and b."
    ),
    "least_common_multiple": (
        "The least common multiple lcm(a,b) is the smallest positive integer divisible by both a and b."
    ),
    "euclidean_algorithm": (
        "The Euclidean algorithm computes gcd(a,b) by repeatedly replacing (a,b) with (b,a mod b)."
    ),
    "bezout_identity": (
        "Bezout identity says there exist integers x,y such that ax+by=gcd(a,b)."
    ),
    "prime_numbers": (
        "A prime number is an integer greater than 1 with exactly two positive divisors: 1 and itself."
    ),
    "composite_numbers": (
        "A composite number is an integer greater than 1 that is not prime."
    ),
    "prime_factorization": (
        "Every positive integer greater than 1 has a unique prime factorization up to order."
    ),
    "divisor_function": (
        "If n=product p_i^e_i, then the number of positive divisors is product (e_i+1)."
    ),
    "sum_of_divisors": (
        "If n=product p_i^e_i, then the sum of positive divisors is product ((p_i^(e_i+1)-1)/(p_i-1))."
    ),
    "modular_arithmetic": (
        "Modular arithmetic studies remainders. a congruent b mod m means m divides a-b."
    ),
    "modular_inverse": (
        "The modular inverse of a modulo m exists exactly when gcd(a,m)=1."
    ),
    "linear_congruence": (
        "The congruence ax congruent b mod m has solutions exactly when gcd(a,m) divides b."
    ),
    "coprime_integers": (
        "Integers a and b are coprime when gcd(a,b)=1."
    ),
    "euler_phi": (
        "Euler's totient function phi(n) counts positive integers up to n that are coprime to n."
    ),
    "fermat_little_theorem": (
        "If p is prime and gcd(a,p)=1, then a^(p-1) congruent 1 mod p."
    ),
    "chinese_remainder_theorem": (
        "The Chinese remainder theorem combines compatible congruences into one congruence modulo the least common multiple of the moduli."
    ),
    "perfect_square": (
        "A perfect square is an integer n such that n=k^2 for some integer k."
    ),
    "parity": (
        "Parity classifies integers as even or odd depending on divisibility by 2."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["elementary_number_theory", "divisibility", "prime_numbers"],
    "divisibility": ["divisibility"],
    "gcd": ["greatest_common_divisor", "euclidean_algorithm"],
    "lcm": ["least_common_multiple", "greatest_common_divisor"],
    "euclidean_algorithm": ["euclidean_algorithm", "greatest_common_divisor"],
    "extended_gcd": ["bezout_identity", "euclidean_algorithm"],
    "prime_check": ["prime_numbers", "composite_numbers"],
    "prime_factorization": ["prime_factorization"],
    "divisor_count": ["divisor_function", "prime_factorization"],
    "sum_divisors": ["sum_of_divisors", "prime_factorization"],
    "mod_reduce": ["modular_arithmetic"],
    "mod_add": ["modular_arithmetic"],
    "mod_multiply": ["modular_arithmetic"],
    "mod_power": ["modular_arithmetic"],
    "mod_inverse": ["modular_inverse", "bezout_identity"],
    "linear_congruence": ["linear_congruence", "modular_inverse"],
    "coprime_check": ["coprime_integers", "greatest_common_divisor"],
    "euler_phi": ["euler_phi", "coprime_integers"],
    "fermat_check": ["fermat_little_theorem", "prime_numbers"],
    "crt_two": ["chinese_remainder_theorem", "modular_arithmetic"],
    "perfect_square_check": ["perfect_square"],
    "parity": ["parity"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "elementary_number_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
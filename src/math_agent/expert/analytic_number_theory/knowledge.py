"""Knowledge base for the Analytic Number Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "analytic_number_theory": (
        "Analytic number theory studies integers and primes using tools from analysis, "
        "such as limits, asymptotics, infinite series, complex functions, zeta functions, "
        "Dirichlet series, and estimates."
    ),
    "prime_counting_function": (
        "The prime counting function pi(x) counts the number of primes less than or equal to x."
    ),
    "prime_number_theorem": (
        "The prime number theorem states that pi(x) is asymptotic to x/log(x)."
    ),
    "logarithmic_integral": (
        "The logarithmic integral li(x) is a refined approximation to the prime counting function."
    ),
    "nth_prime_estimate": (
        "The nth prime satisfies the asymptotic estimate p_n ~= n(log n + log log n)."
    ),
    "riemann_zeta": (
        "The Riemann zeta function is zeta(s)=Sigma 1/n^s for Re(s)>1 and has analytic continuation."
    ),
    "dirichlet_eta": (
        "The Dirichlet eta function is eta(s)=Sigma (-1)^(n-1)/n^s and relates to zeta by "
        "eta(s)=(1-2^(1-s))zeta(s)."
    ),
    "euler_product": (
        "Euler product formula: zeta(s)=Product_p (1-p^-s)^-1 for Re(s)>1, connecting zeta to primes."
    ),
    "chebyshev_functions": (
        "Chebyshev functions theta(x) and psi(x) encode prime powers using logarithmic weights."
    ),
    "chebyshev_theta": ("theta(x)=Sigma_{p<=x} log(p), summing logarithms of primes up to x."),
    "chebyshev_psi": ("psi(x)=Sigma_{n<=x} Lambda(n), where Lambda is the von Mangoldt function."),
    "von_mangoldt": (
        "The von Mangoldt function Lambda(n)=log(p) if n is a power of prime p, and 0 otherwise."
    ),
    "mobius_function": (
        "The Mobius function mu(n)=0 if n has a squared prime factor; otherwise mu(n)=(-1)^k "
        "where k is the number of distinct prime factors."
    ),
    "mertens_function": ("The Mertens function is M(n)=Sigma_{k<=n} mu(k)."),
    "divisor_functions": (
        "Divisor functions include tau(n), the number of divisors, and sigma(n), the sum of divisors."
    ),
    "euler_phi": ("Euler's totient phi(n) counts positive integers up to n that are coprime to n."),
    "harmonic_number": ("The nth harmonic number is H_n=Sigma_{k=1}^n 1/k and grows like log(n)+gamma."),
    "asymptotic_notation": (
        "Asymptotic notation describes limiting growth rates, such as O, o, Theta, and ~."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["analytic_number_theory", "prime_number_theorem", "riemann_zeta"],
    "prime_counting_exact": ["prime_counting_function"],
    "prime_number_theorem_estimate": ["prime_number_theorem", "prime_counting_function"],
    "nth_prime_estimate": ["nth_prime_estimate", "prime_number_theorem"],
    "logarithmic_integral_estimate": ["logarithmic_integral", "prime_counting_function"],
    "chebyshev_theta": ["chebyshev_theta", "chebyshev_functions"],
    "chebyshev_psi": ["chebyshev_psi", "von_mangoldt"],
    "von_mangoldt": ["von_mangoldt", "chebyshev_psi"],
    "mobius": ["mobius_function", "mertens_function"],
    "mertens": ["mertens_function", "mobius_function"],
    "divisor_count": ["divisor_functions"],
    "divisor_sum": ["divisor_functions"],
    "euler_phi": ["euler_phi"],
    "harmonic_number": ["harmonic_number", "asymptotic_notation"],
    "zeta_partial_sum": ["riemann_zeta"],
    "eta_partial_sum": ["dirichlet_eta", "riemann_zeta"],
    "euler_product_zeta": ["euler_product", "riemann_zeta"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "analytic_number_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

"""Knowledge base for the Diophantine Equations Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "diophantine_equations": (
        "Diophantine equations are equations where solutions are required to be integers."
    ),
    "integer_solutions": (
        "Integer-solution problems often use divisibility, modular arithmetic, factorization, and number-theoretic structure."
    ),
    "linear_diophantine_equation": (
        "A linear Diophantine equation ax+by=c has integer solutions iff gcd(a,b) divides c."
    ),
    "bezout_identity": (
        "Bezout identity states that for integers a,b, there exist integers x,y such that ax+by=gcd(a,b)."
    ),
    "general_linear_solution": (
        "If ax+by=c has one solution (x0,y0), then all integer solutions are x=x0+(b/g)t and y=y0-(a/g)t, where g=gcd(a,b)."
    ),
    "linear_congruence": (
        "A linear congruence ax congruent to b mod m has solutions iff gcd(a,m) divides b."
    ),
    "pythagorean_triples": (
        "Pythagorean triples solve a^2+b^2=c^2 in positive integers. Euclid's formula gives a=m^2-n^2, b=2mn, c=m^2+n^2."
    ),
    "pell_equation": (
        "A Pell-type equation has form x^2-Dy^2=N, often with nonsquare positive D."
    ),
    "frobenius_coin_problem": (
        "For coprime positive a,b, the largest integer not representable as ax+by with x,y>=0 is ab-a-b."
    ),
    "modular_obstruction": (
        "A modular obstruction proves no integer solution exists by showing the equation is impossible modulo some integer."
    ),
    "bounded_search": (
        "A bounded brute-force search checks candidate integer values only inside a finite range."
    ),
    "primitive_solution": (
        "A primitive integer solution usually has gcd of all components equal to 1."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["diophantine_equations", "integer_solutions", "linear_diophantine_equation"],
    "bezout_identity": ["bezout_identity"],
    "linear_solvability": ["linear_diophantine_equation"],
    "linear_particular_solution": ["linear_diophantine_equation", "bezout_identity"],
    "linear_general_solution": ["general_linear_solution", "linear_diophantine_equation"],
    "modular_linear_solve": ["linear_congruence"],
    "congruence_solvability": ["linear_congruence"],
    "pythagorean_check": ["pythagorean_triples", "primitive_solution"],
    "pythagorean_generate": ["pythagorean_triples"],
    "pell_check": ["pell_equation"],
    "pell_fundamental_search": ["pell_equation", "bounded_search"],
    "bruteforce_linear_search": ["bounded_search", "linear_diophantine_equation"],
    "nonnegative_linear_solutions": ["bounded_search", "frobenius_coin_problem"],
    "frobenius_two": ["frobenius_coin_problem"],
    "linear_divisibility_check": ["linear_diophantine_equation"],
    "integer_point_on_line": ["linear_diophantine_equation"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "diophantine_equations"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

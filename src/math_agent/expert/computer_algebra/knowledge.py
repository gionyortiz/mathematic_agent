"""Knowledge base for the Computer Algebra Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "computer_algebra": (
        "Computer algebra studies exact symbolic computation, including expression manipulation, "
        "polynomial algebra, symbolic calculus, equation solving, matrix algebra, and algebraic simplification."
    ),
    "symbolic_computation": (
        "Symbolic computation manipulates mathematical expressions exactly rather than approximating them numerically."
    ),
    "simplification": (
        "Simplification transforms an expression into an equivalent but often cleaner or more useful form."
    ),
    "expansion": (
        "Expansion distributes products and powers to produce a sum-of-terms representation."
    ),
    "factorization": (
        "Factorization rewrites expressions as products of simpler expressions."
    ),
    "symbolic_solving": (
        "Symbolic solving finds exact solutions to equations when possible."
    ),
    "polynomial_algebra": (
        "Polynomial algebra studies operations such as degree, roots, division, GCD, resultants, and ideals."
    ),
    "polynomial_gcd": (
        "Polynomial GCD finds the greatest common divisor of two polynomials up to multiplication by units."
    ),
    "polynomial_division": (
        "Polynomial division writes dividend = divisor * quotient + remainder."
    ),
    "rational_expression": (
        "A rational expression is a ratio of polynomials and can often be simplified by canceling common factors."
    ),
    "symbolic_calculus": (
        "Symbolic calculus computes derivatives, integrals, limits, and series exactly when possible."
    ),
    "symbolic_matrix_algebra": (
        "Symbolic matrix algebra computes determinants, inverses, eigenvalues, and other matrix operations exactly."
    ),
    "determinant": (
        "The determinant is a scalar invariant of a square matrix that detects singularity and volume scaling."
    ),
    "eigenvalues": (
        "Eigenvalues are scalar values lambda satisfying Av=lambda v for nonzero vector v."
    ),
    "resultant": (
        "A resultant eliminates a variable from two polynomials and detects common roots."
    ),
    "groebner_basis": (
        "A Groebner basis is a special generating set for a polynomial ideal useful for elimination, solving, and ideal membership."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["computer_algebra", "symbolic_computation", "polynomial_algebra"],
    "simplify": ["simplification", "symbolic_computation"],
    "expand": ["expansion", "symbolic_computation"],
    "factor": ["factorization", "symbolic_computation"],
    "solve_equation": ["symbolic_solving"],
    "polynomial_degree": ["polynomial_algebra"],
    "polynomial_roots": ["polynomial_algebra", "symbolic_solving"],
    "polynomial_gcd": ["polynomial_gcd", "polynomial_algebra"],
    "polynomial_divide": ["polynomial_division", "polynomial_algebra"],
    "rational_simplify": ["rational_expression", "simplification"],
    "derivative": ["symbolic_calculus"],
    "integral": ["symbolic_calculus"],
    "limit": ["symbolic_calculus"],
    "series": ["symbolic_calculus"],
    "substitute": ["symbolic_computation"],
    "determinant": ["determinant", "symbolic_matrix_algebra"],
    "inverse_matrix": ["symbolic_matrix_algebra"],
    "eigenvalues": ["eigenvalues", "symbolic_matrix_algebra"],
    "resultant": ["resultant", "polynomial_algebra"],
    "groebner_basis": ["groebner_basis", "polynomial_algebra"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "computer_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

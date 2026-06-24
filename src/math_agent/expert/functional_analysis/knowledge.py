"""Knowledge base for the functional analysis expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "functional_analysis": (
        "Functional analysis studies vector spaces with norms, inner products, and operator structure, "
        "especially Banach and Hilbert spaces, bounded linear maps, spectra, compactness, duality, and convergence."
    ),
    "hilbert_space": (
        "A Hilbert space is a complete inner-product space. Orthogonality, projections, Fourier-like expansions, "
        "and the Riesz representation theorem are central tools."
    ),
    "banach_space": (
        "A Banach space is a complete normed vector space. Completeness, bounded linear operators, and dual spaces "
        "drive many functional-analysis results."
    ),
    "lp_norm": (
        "The Lp norm is defined by (sum |x_i|^p)^(1/p) for p >= 1, with limiting cases connecting to the supremum norm."
    ),
    "sup_norm": (
        "The supremum norm is max_i |x_i|. It is the p = infinity limit of the Lp family and is useful for uniform control."
    ),
    "inner_product": (
        "An inner product is a bilinear or sesquilinear positive-definite form that induces a norm and orthogonality."
    ),
    "orthogonality_check": (
        "Vectors are orthogonal when their inner product is zero. In Hilbert spaces this means the vectors are perpendicular in the induced geometry."
    ),
    "projection_onto_vector": (
        "Orthogonal projection onto span{u} is ( <x,u> / <u,u> ) u. It is the closest-point approximation in Hilbert spaces."
    ),
    "bounded_operator_norm": (
        "A bounded operator is continuous; its operator norm is the smallest constant C such that ||Tx|| <= C||x||."
    ),
    "adjoint_matrix": (
        "The adjoint of a finite-dimensional operator is represented by the conjugate transpose. For real matrices this is the transpose."
    ),
    "self_adjoint_check": (
        "A self-adjoint operator equals its adjoint. In finite dimensions this is the symmetric or Hermitian condition."
    ),
    "unitary_check": (
        "A unitary operator preserves inner products and has orthonormal columns in matrix form. Its inverse equals its adjoint."
    ),
    "compact_operator": (
        "Compact operators send bounded sets to relatively compact sets. Finite-rank operators are the simplest examples."
    ),
    "spectral_radius": (
        "The spectral radius is the maximum modulus of points in the spectrum, and for finite-dimensional diagonalizable operators it is max |lambda_i|."
    ),
    "resolvent_norm": (
        "The resolvent norm is controlled by the reciprocal distance from a point to the spectrum in finite-dimensional proxy computations."
    ),
    "cauchy_sequence": (
        "A sequence is Cauchy if its tail gaps become arbitrarily small. Completeness ensures Cauchy sequences converge."
    ),
    "strong_convergence": (
        "Strong convergence means convergence in norm. It is stronger than weak convergence and is detected by norm gaps to the limit."
    ),
    "weak_convergence": (
        "Weak convergence means convergence under all continuous linear functionals. It is weaker than norm convergence."
    ),
    "contraction_mapping": (
        "A contraction has Lipschitz constant less than 1, so it admits a unique fixed point by the Banach fixed-point theorem."
    ),
    "parseval_identity": (
        "Parseval's identity equates signal energy with the energy of its coefficient representation in an orthonormal basis."
    ),
    "bessel_inequality": (
        "Bessel's inequality bounds the energy in a partial orthonormal expansion by the total energy of the vector."
    ),
    "hahn_banach_extension": (
        "The Hahn-Banach theorem extends bounded linear functionals without increasing norm."
    ),
    "riesz_representation": (
        "The Riesz representation theorem identifies continuous linear functionals on Hilbert spaces with inner products against a unique vector."
    ),
    "fredholm_index": (
        "The Fredholm index is dim ker(T) - dim coker(T). It is stable under compact perturbations in the classical theory."
    ),
    "integral_operator": (
        "Integral operators with square-integrable kernels are Hilbert-Schmidt and therefore compact in the usual finite-dimensional proxy."
    ),
}


def notes_for(topic: str) -> list[str]:
    notes = [KNOWLEDGE["functional_analysis"]]
    if topic in KNOWLEDGE and topic != "functional_analysis":
        notes.insert(0, KNOWLEDGE[topic])
    return notes

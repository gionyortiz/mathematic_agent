"""Knowledge base for matrix algebra expert module."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "matrix_algebra": "Matrix algebra studies operations on matrices such as addition, multiplication, transpose, determinant, inverse, and rank.",
    "matrix_addition": "Matrix addition: (A + B)_ij = A_ij + B_ij for matrices of equal dimensions.",
    "matrix_subtraction": "Matrix subtraction: (A - B)_ij = A_ij - B_ij for matrices of equal dimensions.",
    "matrix_multiplication": "Matrix multiplication: (AB)_ij = sum_k A_ik * B_kj, requiring cols(A)=rows(B).",
    "matrix_transpose": "Transpose swaps rows and columns: (A^T)_ij = A_ji.",
    "determinant_2x2": "For a 2x2 matrix [[a,b],[c,d]], det(A)=ad-bc.",
    "inverse_2x2": "For 2x2 A=[[a,b],[c,d]], A^{-1}=(1/det(A))*[[d,-b],[-c,a]], when det(A)!=0.",
    "trace": "Trace is the sum of diagonal entries of a square matrix.",
    "rank_2x2": "Rank is the number of linearly independent rows/columns. For 2x2, det!=0 implies rank 2.",
    "scalar_multiplication": "Scalar multiplication: (kA)_ij = k * A_ij.",
    "identity_matrix": "Identity matrix I_n has ones on diagonal and zeros elsewhere.",
    "zero_matrix": "Zero matrix has all entries equal to zero.",
    "matrix_vector_multiplication": "Matrix-vector multiplication: (Av)_i = sum_j A_ij v_j.",
    "hadamard_product": "Hadamard product: (A∘B)_ij = A_ij * B_ij for equal-sized matrices.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["matrix_algebra"],
    "matrix_addition": ["matrix_addition"],
    "matrix_subtraction": ["matrix_subtraction"],
    "matrix_multiplication": ["matrix_multiplication"],
    "matrix_transpose": ["matrix_transpose"],
    "determinant_2x2": ["determinant_2x2"],
    "inverse_2x2": ["inverse_2x2", "determinant_2x2"],
    "trace": ["trace"],
    "rank_2x2": ["rank_2x2", "determinant_2x2"],
    "scalar_multiplication": ["scalar_multiplication"],
    "identity_matrix": ["identity_matrix"],
    "zero_matrix": ["zero_matrix"],
    "matrix_vector_multiplication": ["matrix_vector_multiplication"],
    "hadamard_product": ["hadamard_product"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "matrix_algebra"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]

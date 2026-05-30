"""Linear algebra: vectors, matrices, decompositions via NumPy."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

Matrix = Sequence[Sequence[float]]
Vector = Sequence[float]


class LinearAlgebra:
    """Matrix and vector operations."""

    def matrix_multiply(self, a: Matrix, b: Matrix) -> List[List[float]]:
        return (np.array(a, dtype=float) @ np.array(b, dtype=float)).tolist()

    def determinant(self, a: Matrix) -> float:
        return float(np.linalg.det(np.array(a, dtype=float)))

    def inverse(self, a: Matrix) -> List[List[float]]:
        return np.linalg.inv(np.array(a, dtype=float)).tolist()

    def eigenvalues(self, a: Matrix) -> List[complex]:
        values = np.linalg.eigvals(np.array(a, dtype=float))
        return [complex(v) for v in values]

    def solve_linear_system(self, a: Matrix, b: Vector) -> List[float]:
        """Solve A x = b."""
        return np.linalg.solve(np.array(a, dtype=float), np.array(b, dtype=float)).tolist()

    def dot(self, u: Vector, v: Vector) -> float:
        return float(np.dot(np.array(u, dtype=float), np.array(v, dtype=float)))

    def cross(self, u: Vector, v: Vector) -> List[float]:
        return np.cross(np.array(u, dtype=float), np.array(v, dtype=float)).tolist()

    def norm(self, v: Vector) -> float:
        return float(np.linalg.norm(np.array(v, dtype=float)))

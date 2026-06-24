"""Tests for matrix algebra expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.matrix_algebra.expert import MatrixAlgebraExpert


@pytest.fixture
def expert() -> MatrixAlgebraExpert:
    return MatrixAlgebraExpert()


def test_definition(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("definition matrix algebra")
    assert result.ok
    assert result.verified
    assert result.answer.result["topic"] == "matrix_algebra"


def test_matrix_addition(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("matrix addition A 1 2;3 4 B 5 6;7 8")
    assert result.ok
    assert result.verified
    assert result.answer.result["matrix"] == [[6.0, 8.0], [10.0, 12.0]]


def test_matrix_subtraction(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("matrix subtraction A 5 6;7 8 B 1 2;3 4")
    assert result.ok
    assert result.verified
    assert result.answer.result["matrix"] == [[4.0, 4.0], [4.0, 4.0]]


def test_matrix_multiplication(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("matrix multiplication A 1 2;3 4 B 2 0;1 2")
    assert result.ok
    assert result.verified
    assert result.answer.result["matrix"] == [[4.0, 4.0], [10.0, 8.0]]


def test_transpose(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("transpose A 1 2 3;4 5 6")
    assert result.ok
    assert result.verified
    assert result.answer.result["matrix"] == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]


def test_determinant_2x2(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("determinant A 4 7;2 6")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["determinant"], 10.0)


def test_inverse_2x2(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("inverse A 4 7;2 6")
    assert result.ok
    assert result.verified
    inv = result.answer.result["matrix"]
    assert math.isclose(inv[0][0], 0.6)
    assert math.isclose(inv[0][1], -0.7)
    assert math.isclose(inv[1][0], -0.2)
    assert math.isclose(inv[1][1], 0.4)


def test_trace(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("trace A 1 2;3 4")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["trace"], 5.0)


def test_rank_2x2(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("rank A 1 2;2 4")
    assert result.ok
    assert result.verified
    assert result.answer.result["rank"] == 1


def test_scalar_multiplication(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("scalar multiplication k 3 A 1 2;3 4")
    assert result.ok
    assert result.verified
    assert result.answer.result["matrix"] == [[3.0, 6.0], [9.0, 12.0]]


def test_identity_matrix(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("identity matrix n 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["matrix"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def test_zero_matrix(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("zero matrix rows 2 cols 3")
    assert result.ok
    assert result.verified
    assert result.answer.result["matrix"] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_matrix_vector_multiplication(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("matrix vector multiplication A 1 2;3 4 v 5 6")
    assert result.ok
    assert result.verified
    assert result.answer.result["vector"] == [17.0, 39.0]


def test_hadamard_product(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("hadamard product A 1 2;3 4 B 5 6;7 8")
    assert result.ok
    assert result.verified
    assert result.answer.result["matrix"] == [[5.0, 12.0], [21.0, 32.0]]


def test_invalid_query(expert: MatrixAlgebraExpert) -> None:
    result = expert.run("unknown matrix concept")
    assert result.ok
    assert not result.verified

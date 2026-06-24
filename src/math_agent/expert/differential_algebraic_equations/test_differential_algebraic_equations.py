"""Tests for the differential algebraic equations expert."""

from __future__ import annotations

import math

from math_agent.expert import DifferentialAlgebraicEquationsExpert


def test_define_dae() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("define differential algebraic equations")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_index() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("define dae index")
    assert result.ok
    assert "definition" in result.answer.result


def test_classify_dae() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("classify system has_derivative true has_constraint true")
    assert result.ok
    assert result.answer.result["classification"] == "DAE"


def test_classify_ode() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("classify system has_derivative true has_constraint false")
    assert result.ok
    assert result.answer.result["classification"] == "ODE"


def test_constraint_residual_circle() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("constraint residual expression x^2 + y^2 - 1 values x 0.6 y 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["residual"], 0.0, abs_tol=1e-9)


def test_consistent_initial() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("consistent initial expression x^2 + y^2 - 1 values x 0.6 y 0.8 tolerance 0.000001")
    assert result.ok
    assert result.answer.result["consistent"] is True


def test_solve_algebraic_variable() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("solve algebraic variable equation z + x - 3 variable z x 1")
    assert result.ok
    assert result.answer.result["solutions"] == ["2"]


def test_semi_explicit_residual() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("semi explicit residual differential xdot - z algebraic x + z - 3 values xdot 2 x 1 z 2")
    assert result.ok
    assert math.isclose(result.answer.result["differential_residual"], 0.0)
    assert math.isclose(result.answer.result["algebraic_residual"], 0.0)


def test_mass_matrix_singular() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("mass matrix singular matrix 1 0;0 0")
    assert result.ok
    assert result.answer.result["singular"] is True


def test_mass_matrix_classify() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("mass matrix classify matrix 1 0;0 0")
    assert result.ok
    assert result.answer.result["classification"] == "singular mass-matrix DAE form"


def test_dae_residual() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("dae residual expression xdot + x - z values xdot 2 x 1 z 3")
    assert result.ok
    assert math.isclose(result.answer.result["residual"], 0.0)


def test_algebraic_jacobian() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("algebraic jacobian expression x + z^2 - 3 variable z")
    assert result.ok
    assert result.answer.result["jacobian"] == "2*z"


def test_index1_check() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("index1 check jacobian 4")
    assert result.ok
    assert result.answer.result["index1_likely"] is True


def test_project_circle_constraint() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("project constraint circle x 2 y 0 radius 1")
    assert result.ok
    assert result.answer.result["projected"] == [1.0, 0.0]
    assert math.isclose(result.answer.result["residual"], 0.0)


def test_euler_projected_circle() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("euler projected circle x 1 y 0 vx 0 vy 1 h 0.1 radius 1")
    assert result.ok
    assert "projected" in result.answer.result
    x, y = result.answer.result["projected"]
    assert math.isclose(x * x + y * y, 1.0)


def test_pendulum_constraint() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("pendulum constraint x 0 y -1 length 1")
    assert result.ok
    assert result.answer.result["satisfied"] is True


def test_hidden_constraint_circle() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("hidden constraint derivative circle x 1 y 0 vx 0 vy 1")
    assert result.ok
    assert result.answer.result["satisfied"] is True


def test_baumgarte_correction() -> None:
    expert = DifferentialAlgebraicEquationsExpert()
    result = expert.run("baumgarte correction constraint 0.1 derivative 0.2 alpha 2 beta 3")
    assert result.ok
    assert math.isclose(result.answer.result["correction_without_gddot"], 1.3)

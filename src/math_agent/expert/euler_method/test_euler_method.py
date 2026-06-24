"""Tests for the Euler Method expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import EulerMethodExpert


@pytest.fixture()
def expert() -> EulerMethodExpert:
    return EulerMethodExpert()


def test_define_euler_method(expert: EulerMethodExpert) -> None:
    result = expert.run("define euler method")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_explicit_euler(expert: EulerMethodExpert) -> None:
    result = expert.run("define explicit euler")
    assert result.ok
    assert "definition" in result.answer.result


def test_euler_one_step_y_prime_y(expert: EulerMethodExpert) -> None:
    result = expert.run("euler one step expression y t0 0 y0 1 h 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["t_next"], 0.1)
    assert math.isclose(result.answer.result["y_next"], 1.1)
    assert math.isclose(result.answer.result["slope"], 1.0)


def test_euler_one_step_t_plus_y(expert: EulerMethodExpert) -> None:
    result = expert.run("euler one step expression t + y t0 0 y0 1 h 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["y_next"], 1.1)


def test_euler_integrate_steps(expert: EulerMethodExpert) -> None:
    result = expert.run("euler integrate expression y t0 0 y0 1 h 0.1 steps 3")
    assert result.ok
    assert len(result.answer.result["table"]) == 4
    assert math.isclose(result.answer.result["final_y"], 1.331)


def test_euler_integrate_to(expert: EulerMethodExpert) -> None:
    result = expert.run("euler integrate to expression y t0 0 y0 1 h 0.1 t_end 0.3")
    assert result.ok
    assert result.answer.result["steps"] == 3
    assert math.isclose(result.answer.result["final_t"], 0.3)
    assert math.isclose(result.answer.result["final_y"], 1.331)


def test_euler_table(expert: EulerMethodExpert) -> None:
    result = expert.run("euler table expression t + y t0 0 y0 1 h 0.1 steps 2")
    assert result.ok
    table = result.answer.result["table"]
    assert len(table) == 3
    assert table[0]["n"] == 0
    assert math.isclose(table[1]["y"], 1.1)


def test_linear_test_equation(expert: EulerMethodExpert) -> None:
    result = expert.run("euler linear test lambda -2 y0 1 h 0.1 steps 5")
    assert result.ok
    assert math.isclose(result.answer.result["amplification_factor"], 0.8)
    assert math.isclose(result.answer.result["final_y"], 0.8**5)


def test_euler_stability_true(expert: EulerMethodExpert) -> None:
    result = expert.run("euler stability lambda -2 h 0.5")
    assert result.ok
    assert result.answer.result["stable"] is True
    assert result.answer.result["amplification_magnitude"] == 0


def test_euler_stability_false(expert: EulerMethodExpert) -> None:
    result = expert.run("euler stability lambda -2 h 1.5")
    assert result.ok
    assert result.answer.result["stable"] is False


def test_max_stable_step(expert: EulerMethodExpert) -> None:
    result = expert.run("euler stable step max lambda -2")
    assert result.ok
    assert result.answer.result["max_h"] == 1


def test_local_truncation_bound(expert: EulerMethodExpert) -> None:
    result = expert.run("local truncation bound h 0.1 max_second_derivative 2")
    assert result.ok
    assert math.isclose(result.answer.result["bound"], 0.01)


def test_global_error_bound(expert: EulerMethodExpert) -> None:
    result = expert.run("global error bound h 0.1 interval 1 lipschitz 1 max_second_derivative 2")
    assert result.ok
    expected = (0.1 * 2 / 2) * (math.e - 1)
    assert math.isclose(result.answer.result["bound"], expected)


def test_absolute_error(expert: EulerMethodExpert) -> None:
    result = expert.run("euler absolute error approximate 1.1 exact 1.105170185")
    assert result.ok
    assert math.isclose(result.answer.result["absolute_error"], abs(1.1 - 1.105170185))


def test_relative_error(expert: EulerMethodExpert) -> None:
    result = expert.run("euler relative error approximate 1.1 exact 1.105170185")
    assert result.ok
    expected = abs(1.1 - 1.105170185) / abs(1.105170185)
    assert math.isclose(result.answer.result["relative_error"], expected)


def test_step_count(expert: EulerMethodExpert) -> None:
    result = expert.run("step count t0 0 t_end 1 h 0.1")
    assert result.ok
    assert result.answer.result["steps"] == 10
    assert result.answer.result["exact_division"] is True
"""Tests for the delay differential equations expert."""

from __future__ import annotations

import math

from math_agent.expert import DelayDifferentialEquationsExpert


def test_define_delay_differential_equations() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("define delay differential equations")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_method_of_steps() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("define method of steps")
    assert result.ok
    assert "definition" in result.answer.result


def test_classify_dde() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("classify dde equation retarded")
    assert result.ok
    assert result.answer.result["classification"] == "retarded DDE"


def test_delay_state_time() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("delay state time 5 delay 2")
    assert result.ok
    assert result.answer.result["delayed_time"] == 3


def test_linear_dde_derivative() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("linear dde derivative a -1 y 2 b 0.5 y_delay 3")
    assert result.ok
    assert math.isclose(result.answer.result["derivative"], -0.5)


def test_delayed_logistic_step() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("delayed logistic step r 1 k 10 y 2 y_delay 3 h 0.1")
    assert result.ok
    expected_derivative = 1 * 2 * (1 - 3 / 10)
    assert math.isclose(result.answer.result["derivative"], expected_derivative)
    assert math.isclose(result.answer.result["next_y"], 2 + 0.1 * expected_derivative)


def test_linear_equilibrium_zero() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("linear equilibrium a -1 b 0.5")
    assert result.ok
    assert result.answer.result["equilibrium"] == 0.0


def test_characteristic_equation() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("characteristic equation linear dde a -1 b 0.5 delay 2")
    assert result.ok
    assert result.answer.result["equation"] == "lambda - (-1) - (0.5)*exp(-lambda*2) = 0"


def test_stability_heuristic_low_risk() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("stability heuristic linear dde a -2 b 0.5 delay 1")
    assert result.ok
    assert result.answer.result["risk"] == "low"


def test_stability_heuristic_high_risk() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("stability heuristic linear dde a -0.5 b 2 delay 1")
    assert result.ok
    assert result.answer.result["risk"] == "high"


def test_constant_history_table() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("history constant value 5 from -2 to 0 step 1")
    assert result.ok
    assert result.answer.result["times"] == [-2, -1, 0]
    assert result.answer.result["values"] == [5, 5, 5]


def test_interpolate_history() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("interpolate history times 0 1 2 values 10 20 30 query 1.5")
    assert result.ok
    assert result.answer.result["interpolated"] == 25


def test_euler_linear_dde() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("dde euler linear a -1 b 0.5 delay 1 history 1 t_end 2 h 0.1")
    assert result.ok
    assert "final_value" in result.answer.result
    assert len(result.answer.result["trace"]) > 1


def test_euler_feedback_dde() -> None:
    expert = DelayDifferentialEquationsExpert()
    result = expert.run("dde euler feedback gain -2 delay 0.5 history 1 t_end 1 h 0.1")
    assert result.ok
    assert "final_value" in result.answer.result
    assert len(result.answer.result["trace"]) > 1

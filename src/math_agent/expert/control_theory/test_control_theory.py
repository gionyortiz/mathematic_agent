"""Tests for the control theory expert."""

from __future__ import annotations

import math

from math_agent.expert import ControlTheoryExpert


def test_define_control_theory() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("define control theory")
    assert result.ok
    assert "definition" in result.answer.result
    assert result.verified


def test_closed_loop_gain() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("closed loop gain plant 10 feedback 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["closed_loop_gain"], 5.0)
    assert result.verified


def test_closed_loop_transfer_gain() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("closed loop transfer plant 5 controller 2 feedback 1")
    assert result.ok
    assert math.isclose(result.answer.result["open_loop_gain"], 10.0)
    assert math.isclose(result.answer.result["closed_loop_gain"], 10 / 11)
    assert result.verified


def test_open_loop_gain() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("open loop gain plant 5 controller 2")
    assert result.ok
    assert math.isclose(result.answer.result["open_loop_gain"], 10)
    assert result.verified


def test_first_order_final_value() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("first order final value gain 2 input 3")
    assert result.ok
    assert math.isclose(result.answer.result["final_value"], 6)
    assert result.verified


def test_first_order_time_constant_rc() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("first order time constant resistance 10 capacitance 0.01")
    assert result.ok
    assert math.isclose(result.answer.result["tau"], 0.1)
    assert result.verified


def test_first_order_step_response() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("first order response gain 2 input 1 tau 0.5 time 1")
    assert result.ok
    expected = 2 * (1 - math.exp(-2))
    assert math.isclose(result.answer.result["response"], expected)
    assert result.verified


def test_second_order_metrics() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("second order metrics damping 0.5 natural frequency 10")
    assert result.ok
    assert "percent_overshoot" in result.answer.result
    assert "settling_time_2_percent" in result.answer.result
    assert result.verified


def test_percent_overshoot() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("percent overshoot damping 0.5")
    assert result.ok
    expected = math.exp((-0.5 * math.pi) / math.sqrt(1 - 0.5**2)) * 100
    assert math.isclose(result.answer.result["percent_overshoot"], expected)
    assert result.verified


def test_settling_time() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("settling time damping 0.5 natural frequency 10")
    assert result.ok
    assert math.isclose(result.answer.result["settling_time"], 0.8)
    assert result.verified


def test_rise_time() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("rise time natural frequency 10 damping 0.5")
    assert result.ok
    assert result.answer.result["rise_time"] > 0
    assert result.verified


def test_steady_state_error() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("steady state error position gain 9")
    assert result.ok
    assert math.isclose(result.answer.result["steady_state_error"], 0.1)
    assert result.verified


def test_pid_output() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("pid output kp 2 ki 1 kd 0.5 error 3 integral 4 derivative 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["output"], 10.1)
    assert result.verified


def test_proportional_control() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("proportional control kp 4 error 2")
    assert result.ok
    assert math.isclose(result.answer.result["output"], 8)
    assert result.verified


def test_pole_stability_stable() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("pole stability poles -1 -2 -3")
    assert result.ok
    assert result.answer.result["stable"] is True
    assert result.answer.result["classification"] == "asymptotically stable"
    assert result.verified


def test_pole_stability_unstable() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("pole stability poles -1 0.5 -3")
    assert result.ok
    assert result.answer.result["stable"] is False
    assert result.answer.result["classification"] == "unstable"
    assert result.verified


def test_routh_second_order() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("routh second order a2 1 a1 3 a0 2")
    assert result.ok
    assert result.answer.result["stable"] is True
    assert result.verified


def test_routh_third_order() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("routh third order a3 1 a2 6 a1 11 a0 6")
    assert result.ok
    assert result.answer.result["stable"] is True
    assert result.verified


def test_controllability_2x2() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("controllability 2x2 A 0 1;-2 -3 B 0;1")
    assert result.ok
    assert result.answer.result["controllable"] is True
    assert result.verified


def test_observability_2x2() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("observability 2x2 A 0 1;-2 -3 C 1 0")
    assert result.ok
    assert result.answer.result["observable"] is True
    assert result.verified


def test_state_space_dimensions() -> None:
    expert = ControlTheoryExpert()
    result = expert.run("state space dimensions states 4 inputs 2 outputs 3")
    assert result.ok
    assert result.answer.result["A"] == [4, 4]
    assert result.answer.result["B"] == [4, 2]
    assert result.answer.result["C"] == [3, 4]
    assert result.answer.result["D"] == [3, 2]
    assert result.verified

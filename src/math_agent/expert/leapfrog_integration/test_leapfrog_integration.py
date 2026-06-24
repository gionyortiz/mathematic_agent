import math

from math_agent.expert.leapfrog_integration.expert import LeapfrogIntegrationExpert


def test_definition():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("define leapfrog integration")
    assert result.ok
    assert "definition" in result.answer.result


def test_kdk_step_constant_acc():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("kdk step constant acc x 1 v 2 a -1 dt 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["v_half"], 1.95)
    assert math.isclose(result.answer.result["x_next"], 1.195)
    assert math.isclose(result.answer.result["v_next"], 1.9)


def test_dkd_step_constant_acc():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("dkd step constant acc x 1 v 2 a -1 dt 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["x_half"], 1.1)
    assert math.isclose(result.answer.result["x_next"], 1.195)
    assert math.isclose(result.answer.result["v_next"], 1.9)


def test_harmonic_acceleration():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("harmonic acceleration omega 2 x 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["a"], -2.0)


def test_harmonic_kdk_step():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("harmonic kdk step x 1 v 0 omega 2 dt 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["x_next"], 0.98)
    assert math.isclose(result.answer.result["v_next"], -0.396)


def test_harmonic_energy():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("harmonic energy x 1 v 0 omega 2")
    assert result.ok
    assert math.isclose(result.answer.result["energy"], 2.0)


def test_harmonic_simulation():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("harmonic simulation x 1 v 0 omega 2 dt 0.1 steps 10")
    assert result.ok
    assert "x" in result.answer.result
    assert "v" in result.answer.result
    assert "energy_final" in result.answer.result


def test_stability_condition():
    expert = LeapfrogIntegrationExpert()
    stable = expert.run("stability condition omega 2 dt 0.5")
    unstable = expert.run("stability condition omega 2 dt 1.5")
    assert stable.ok and unstable.ok
    assert stable.answer.result["stable"] is True
    assert unstable.answer.result["stable"] is False


def test_phase_space_det():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("phase space det omega 2 dt 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["det"], 1.0)


def test_energy_drift():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("energy drift energies 1.0 1.01 0.99 1.0")
    assert result.ok
    assert math.isclose(result.answer.result["drift"], 0.02)


def test_half_step_velocity():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("half step velocity v 2 a -1 dt 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["v_half"], 1.95)


def test_midpoint_velocity():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("midpoint velocity v_half 1.95 a -1 dt 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["v"], 1.9)


def test_steps_for_duration():
    expert = LeapfrogIntegrationExpert()
    result = expert.run("steps for duration duration 1.0 dt 0.1")
    assert result.ok
    assert result.answer.result["steps"] == 10


def test_parser_specificity_harmonic_simulation_before_harmonic_step():
    expert = LeapfrogIntegrationExpert()
    parsed = expert.parse("harmonic simulation x 1 v 0 omega 2 dt 0.1 steps 10")
    assert parsed["kind"] == "harmonic_simulation"

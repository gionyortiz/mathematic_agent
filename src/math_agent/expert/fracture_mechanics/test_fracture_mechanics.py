from __future__ import annotations

import math

from math_agent.expert.fracture_mechanics.expert import FractureMechanicsExpert


def test_define_fracture_mechanics() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("define fracture mechanics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_stress_intensity_factor() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("define stress intensity factor")
    assert result.ok
    assert "definition" in result.answer.result


def test_mode_i_stress_intensity() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("stress intensity mode1 stress 100e6 crack_length 0.01 geometry 1.12")
    assert result.ok
    expected = 1.12 * 100e6 * math.sqrt(math.pi * 0.01)
    assert math.isclose(result.answer.result["k"], expected)


def test_delta_k() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("delta k stress_range 100e6 crack_length 0.01 geometry 1.12")
    assert result.ok
    expected = 1.12 * 100e6 * math.sqrt(math.pi * 0.01)
    assert math.isclose(result.answer.result["delta_k"], expected)


def test_fracture_check() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("fracture check k 20e6 toughness 30e6")
    assert result.ok
    assert result.answer.result["safe"] is True
    assert result.answer.result["critical"] is False
    assert result.answer.result["margin"] == 10e6


def test_fracture_safety_factor() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("fracture safety factor k 20e6 toughness 30e6")
    assert result.ok
    assert result.answer.result["safety_factor"] == 1.5


def test_critical_crack_length() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("critical crack length toughness 30e6 stress 100e6 geometry 1.12")
    assert result.ok
    expected = (30e6 / (1.12 * 100e6)) ** 2 / math.pi
    assert math.isclose(result.answer.result["crack_length"], expected)


def test_critical_stress() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("critical stress toughness 30e6 crack_length 0.01 geometry 1.12")
    assert result.ok
    expected = 30e6 / (1.12 * math.sqrt(math.pi * 0.01))
    assert math.isclose(result.answer.result["stress"], expected)


def test_effective_modulus() -> None:
    expert = FractureMechanicsExpert()

    plane_stress = expert.run("effective modulus mode plane_stress young 200e9 poisson 0.3")
    plane_strain = expert.run("effective modulus mode plane_strain young 200e9 poisson 0.3")

    assert plane_stress.ok
    assert plane_strain.ok
    assert plane_stress.answer.result["effective_modulus"] == 200e9
    assert math.isclose(plane_strain.answer.result["effective_modulus"], 200e9 / (1 - 0.3**2))


def test_energy_release_rate() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("energy release rate k 20e6 young 200e9 poisson 0.3 mode plane_stress")
    assert result.ok
    expected = (20e6**2) / 200e9
    assert math.isclose(result.answer.result["g"], expected)


def test_k_from_energy_release_rate() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("k from energy g 1000 young 200e9 poisson 0.3 mode plane_stress")
    assert result.ok
    expected = math.sqrt(1000 * 200e9)
    assert math.isclose(result.answer.result["k"], expected)


def test_fracture_toughness_from_stress() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("fracture toughness from stress stress 100e6 crack_length 0.01 geometry 1.12")
    assert result.ok
    expected = 1.12 * 100e6 * math.sqrt(math.pi * 0.01)
    assert math.isclose(result.answer.result["toughness"], expected)


def test_griffith_stress() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("griffith stress young 70e9 surface_energy 1 crack_length 0.001 geometry 1")
    assert result.ok
    expected = math.sqrt(2 * 70e9 * 1 / (math.pi * 0.001))
    assert math.isclose(result.answer.result["stress"], expected)


def test_paris_increment() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("paris increment c 1e-12 delta_k 10e6 m 3 cycles 1000")
    assert result.ok
    expected_da_dn = 1e-12 * (10e6**3)
    assert math.isclose(result.answer.result["da_dN"], expected_da_dn)
    assert math.isclose(result.answer.result["delta_a"], expected_da_dn * 1000)


def test_paris_cycles() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("paris cycles c 1e-12 stress_range 100e6 geometry 1 crack_initial 0.005 crack_final 0.01 m 3")
    assert result.ok
    assert result.answer.result["cycles"] > 0


def test_r_ratio() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("r ratio min_stress 10 max_stress 100")
    assert result.ok
    assert result.answer.result["r_ratio"] == 0.1


def test_mixed_mode_equivalent_k() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("mixed mode equivalent ki 10e6 kii 5e6 kiii 0")
    assert result.ok
    assert math.isclose(result.answer.result["k_equivalent"], math.sqrt(10e6**2 + 5e6**2))


def test_plastic_zone_plane_stress() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("plastic zone k 20e6 yield_stress 400e6 mode plane_stress")
    assert result.ok
    expected = (20e6 / 400e6) ** 2 / (2 * math.pi)
    assert math.isclose(result.answer.result["plastic_zone_radius"], expected)


def test_small_scale_yielding() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run(
        "small scale yielding k 20e6 yield_stress 400e6 crack_length 0.01 max_ratio 0.1 mode plane_stress"
    )
    assert result.ok
    assert result.answer.result["valid"] is True
    assert result.answer.result["ratio"] < 0.1


def test_edge_crack_correction() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("edge crack correction crack_length 0.01 width 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["a_over_w"], 0.1)
    assert result.answer.result["geometry"] > 1.0


def test_j_integral_from_k() -> None:
    expert = FractureMechanicsExpert()
    result = expert.run("j integral from k k 20e6 young 200e9 poisson 0.3 mode plane_stress")
    assert result.ok
    expected = (20e6**2) / 200e9
    assert math.isclose(result.answer.result["j"], expected)

"""Tests for the Engineering Mathematics expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import EngineeringMathematicsExpert


@pytest.fixture()
def expert() -> EngineeringMathematicsExpert:
    return EngineeringMathematicsExpert()


def test_define_engineering_mathematics(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("define engineering mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_vector_magnitude(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("vector magnitude values 3 4")
    assert result.ok
    assert result.answer.result["magnitude"] == 5


def test_dot_product(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("dot product a 1 2 3 b 4 5 6")
    assert result.ok
    assert result.answer.result["dot"] == 32


def test_cross_product(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("cross product a 1 0 0 b 0 1 0")
    assert result.ok
    assert result.answer.result["cross"] == [0.0, 0.0, 1.0]


def test_resultant_force(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("resultant force vectors 10 0;0 5")
    assert result.ok
    assert result.answer.result["resultant"] == [10.0, 5.0]


def test_moment_force(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("moment force 10 distance 2 angle 90")
    assert result.ok
    assert math.isclose(result.answer.result["moment"], 20.0)


def test_torque_vector(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("torque vector r 1 0 0 f 0 10 0")
    assert result.ok
    assert result.answer.result["torque"] == [0.0, 0.0, 10.0]


def test_equilibrium(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("equilibrium force sum_fx 0 sum_fy 0 sum_m 0")
    assert result.ok
    assert result.answer.result["equilibrium"] is True


def test_stress_strain_safety(expert: EngineeringMathematicsExpert) -> None:
    assert expert.run("stress force 1000 area 0.01").answer.result["stress"] == 100000
    assert expert.run("strain delta_length 0.002 length 1").answer.result["strain"] == 0.002
    assert expert.run("safety factor strength 250000000 stress 125000000").answer.result["safety_factor"] == 2


def test_beam_bending_stress(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("beam bending stress moment 1000 c 0.05 inertia 1e-6")
    assert result.ok
    assert result.answer.result["stress"] == 50000000


def test_pressure_density_flow(expert: EngineeringMathematicsExpert) -> None:
    assert expert.run("pressure force 1000 area 0.5").answer.result["pressure"] == 2000
    assert expert.run("density mass 10 volume 2").answer.result["density"] == 5
    assert expert.run("flow rate area 0.1 velocity 3").answer.result["flow_rate"] == 0.30000000000000004


def test_reynolds(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("reynolds density 1000 velocity 2 length 0.05 viscosity 0.001")
    assert result.ok
    assert result.answer.result["reynolds"] == 100000


def test_heat_transfer(expert: EngineeringMathematicsExpert) -> None:
    conduction = expert.run("conduction heat k 200 area 0.01 delta_temp 50 length 0.1")
    convection = expert.run("convection heat h 25 area 2 delta_temp 10")
    assert conduction.ok
    assert convection.ok
    assert conduction.answer.result["heat_rate"] == 1000
    assert convection.answer.result["heat_rate"] == 500


def test_thermal_resistance(expert: EngineeringMathematicsExpert) -> None:
    rc = expert.run("thermal resistance conduction length 0.1 k 200 area 0.01")
    rv = expert.run("thermal resistance convection h 25 area 2")
    assert rc.ok
    assert rv.ok
    assert math.isclose(rc.answer.result["resistance"], 0.05)
    assert math.isclose(rv.answer.result["resistance"], 0.02)


def test_ohms_and_power(expert: EngineeringMathematicsExpert) -> None:
    assert expert.run("ohms voltage current 2 resistance 5").answer.result["voltage"] == 10
    assert expert.run("electric power voltage 10 current 2").answer.result["power"] == 20


def test_linear_interpolation(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("linear interpolation x0 0 y0 0 x1 10 y1 100 x 2.5")
    assert result.ok
    assert result.answer.result["y"] == 25


def test_percent_error(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("percent error measured 98 true 100")
    assert result.ok
    assert result.answer.result["percent_error"] == 2


def test_rms(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("rms values 1 2 3")
    assert result.ok
    assert math.isclose(result.answer.result["rms"], math.sqrt(14 / 3))


def test_numerical_derivative(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("numerical derivative y0 10 y1 15 dx 0.5")
    assert result.ok
    assert result.answer.result["derivative"] == 10


def test_trapezoidal_integration(expert: EngineeringMathematicsExpert) -> None:
    result = expert.run("trapezoidal integration x 0 1 2 y 0 1 4")
    assert result.ok
    assert result.answer.result["integral"] == 3.0
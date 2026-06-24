"""Tests for FluidDynamicsMathematicsExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FluidDynamicsMathematicsExpert


@pytest.fixture()
def expert() -> FluidDynamicsMathematicsExpert:
    return FluidDynamicsMathematicsExpert()


def test_define_fluid_dynamics_mathematics(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("define fluid dynamics mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_reynolds_number(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("reynolds number rho 1000 velocity 2 length 0.05 viscosity 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["reynolds_number"], 100000.0)


def test_kinematic_viscosity(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("kinematic viscosity viscosity 0.001 density 1000")
    assert result.ok
    assert math.isclose(result.answer.result["kinematic_viscosity"], 1e-6)


def test_mach_number(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("mach number velocity 170 sound_speed 340")
    assert result.ok
    assert math.isclose(result.answer.result["mach_number"], 0.5)


def test_froude_number(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("froude number velocity 4 length 2 gravity 9.81")
    assert result.ok
    expected = 4 / math.sqrt(9.81 * 2)
    assert math.isclose(result.answer.result["froude_number"], expected)


def test_euler_number(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("euler number pressure_drop 500 density 1000 velocity 2")
    assert result.ok
    assert math.isclose(result.answer.result["euler_number"], 0.125)


def test_weber_number(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("weber number density 1000 velocity 3 length 0.1 surface_tension 0.072")
    assert result.ok
    expected = 1000 * 9 * 0.1 / 0.072
    assert math.isclose(result.answer.result["weber_number"], expected)


def test_capillary_number(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("capillary number viscosity 0.001 velocity 1 surface_tension 0.072")
    assert result.ok
    assert math.isclose(result.answer.result["capillary_number"], 0.001 / 0.072)


def test_strouhal_number(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("strouhal number frequency 2 length 0.5 velocity 5")
    assert result.ok
    assert math.isclose(result.answer.result["strouhal_number"], 0.2)


def test_dynamic_pressure(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("dynamic pressure density 1.2 velocity 30")
    assert result.ok
    assert math.isclose(result.answer.result["dynamic_pressure"], 540.0)


def test_stagnation_pressure(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("stagnation pressure static_pressure 101325 density 1.2 velocity 30")
    assert result.ok
    assert math.isclose(result.answer.result["stagnation_pressure"], 101865.0)


def test_continuity_velocity(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("continuity velocity area1 0.1 velocity1 2 area2 0.05")
    assert result.ok
    assert math.isclose(result.answer.result["velocity2"], 4.0)


def test_continuity_area(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("continuity area area1 0.1 velocity1 2 velocity2 4")
    assert result.ok
    assert math.isclose(result.answer.result["area2"], 0.05)


def test_volumetric_flow_rate(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("volumetric flow rate area 0.2 velocity 3")
    assert result.ok
    assert math.isclose(result.answer.result["volumetric_flow_rate"], 0.6)


def test_volumetric_flow_rate_pipe(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("volumetric flow rate pipe diameter 0.1 velocity 2")
    assert result.ok
    expected = math.pi * (0.1**2) / 4 * 2
    assert math.isclose(result.answer.result["volumetric_flow_rate"], expected)


def test_mass_flow_rate(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("mass flow rate density 1000 volumetric_flow_rate 0.01")
    assert result.ok
    assert math.isclose(result.answer.result["mass_flow_rate"], 10.0)


def test_bernoulli_pressure_drop(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("bernoulli pressure drop density 1000 velocity1 2 velocity2 4")
    assert result.ok
    assert math.isclose(result.answer.result["pressure_drop"], 6000.0)


def test_bernoulli_pressure_drop_with_elevation(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("bernoulli pressure drop with elevation density 1000 velocity1 2 velocity2 3 z1 1 z2 4")
    assert result.ok
    expected = 0.5 * 1000 * (9 - 4) + 1000 * 9.81 * 3
    assert math.isclose(result.answer.result["pressure_drop"], expected)


def test_hydrostatic_pressure(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("hydrostatic pressure density 1000 depth 5")
    assert result.ok
    assert math.isclose(result.answer.result["pressure"], 49050.0)


def test_laminar_pipe_pressure_drop(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("laminar pipe pressure drop viscosity 0.001 length 10 velocity 1 diameter 0.05")
    assert result.ok
    assert math.isclose(result.answer.result["pressure_drop"], 128.0)


def test_hydraulic_diameter(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("hydraulic diameter area 0.02 wetted_perimeter 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["hydraulic_diameter"], 0.1)


def test_friction_factor_laminar(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("friction factor laminar reynolds 800")
    assert result.ok
    assert math.isclose(result.answer.result["friction_factor"], 0.08)


def test_darcy_weisbach_pressure_drop(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("darcy weisbach pressure drop friction_factor 0.02 length 10 diameter 0.1 density 1000 velocity 2")
    assert result.ok
    expected = 0.02 * (10 / 0.1) * 0.5 * 1000 * 4
    assert math.isclose(result.answer.result["pressure_drop"], expected)


def test_wall_shear_stress(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("wall shear stress friction_factor 0.02 density 1000 velocity 2")
    assert result.ok
    assert math.isclose(result.answer.result["wall_shear_stress"], 10.0)


def test_head_loss_from_pressure_drop(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("head loss from pressure drop pressure_drop 5000 density 1000 gravity 9.81")
    assert result.ok
    assert math.isclose(result.answer.result["head_loss"], 5000 / (1000 * 9.81))


def test_pressure_drop_from_head_loss(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("pressure drop from head loss density 1000 gravity 9.81 head_loss 3")
    assert result.ok
    assert math.isclose(result.answer.result["pressure_drop"], 29430.0)


def test_newtonian_shear_stress(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("newtonian shear stress viscosity 0.001 du_dy 100")
    assert result.ok
    assert math.isclose(result.answer.result["shear_stress"], 0.1)


def test_couette_shear_rate(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("couette shear rate top_velocity 2 gap 0.01")
    assert result.ok
    assert math.isclose(result.answer.result["shear_rate"], 200.0)


def test_pump_power(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("pump power density 1000 gravity 9.81 flow_rate 0.01 head 20 efficiency 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["hydraulic_power"], 1962.0)
    assert math.isclose(result.answer.result["shaft_power"], 2452.5)


def test_buoyant_force(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("buoyant force density 1000 gravity 9.81 displaced_volume 0.002")
    assert result.ok
    assert math.isclose(result.answer.result["buoyant_force"], 19.62)


def test_stokes_terminal_velocity(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run(
        "stokes terminal velocity particle_radius 0.001 particle_density 2500 fluid_density 1000 viscosity 0.001 gravity 9.81"
    )
    assert result.ok
    expected = (2.0 / 9.0) * (0.001**2) * (2500 - 1000) * 9.81 / 0.001
    assert math.isclose(result.answer.result["terminal_velocity"], expected)


def test_compressibility_pressure_change(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run(
        "compressibility pressure change bulk_modulus 2200000000 density_change 2 reference_density 1000"
    )
    assert result.ok
    assert math.isclose(result.answer.result["pressure_change"], 4_400_000.0)


def test_parse_error_on_unknown_query(expert: FluidDynamicsMathematicsExpert) -> None:
    result = expert.run("please classify this random sentence")
    assert result.ok is False
    assert result.error is not None

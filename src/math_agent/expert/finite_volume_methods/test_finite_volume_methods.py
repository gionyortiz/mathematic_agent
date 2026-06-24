"""Tests for FiniteVolumeMethodsExpert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import FiniteVolumeMethodsExpert


@pytest.fixture()
def expert() -> FiniteVolumeMethodsExpert:
    return FiniteVolumeMethodsExpert()


def test_define_finite_volume_methods(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("define finite volume methods")
    assert result.ok
    assert "definition" in result.answer.result


def test_cell_average(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("cell average values 1 2 3 4")
    assert result.ok
    assert math.isclose(result.answer.result["average"], 2.5)


def test_total_mass(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("total mass cells 1 2 3 dx 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["mass"], 3.0)


def test_upwind_flux_positive_velocity(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("upwind flux velocity 2 left 3 right 1")
    assert result.ok
    assert math.isclose(result.answer.result["flux"], 6.0)


def test_lax_friedrichs_flux(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("lax friedrichs flux velocity 2 left 3 right 1 alpha 2")
    assert result.ok
    expected = 0.5 * (2 * 3 + 2 * 1) - 0.5 * 2 * (1 - 3)
    assert math.isclose(result.answer.result["flux"], expected)


def test_rusanov_flux(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("rusanov flux velocity 2 left 3 right 1")
    assert result.ok
    expected = 0.5 * (2 * 3 + 2 * 1) - 0.5 * 2 * (1 - 3)
    assert math.isclose(result.answer.result["flux"], expected)


def test_burgers_godunov_flux(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("burgers godunov flux left 2 right -1")
    assert result.ok
    assert math.isclose(result.answer.result["flux"], 2.0)


def test_cfl_number(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("cfl number velocity 2 dt 0.1 dx 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["cfl"], 0.4)
    assert result.answer.result["stable"] is True


def test_stable_dt_from_cfl(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("stable dt from cfl velocity 2 dx 0.5 cfl_target 0.8")
    assert result.ok
    assert math.isclose(result.answer.result["dt"], 0.2)


def test_advection_upwind_step(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("advection upwind step cells 1 2 3 velocity 1 dt 0.1 dx 1")
    assert result.ok
    expected = [1.2, 1.9, 2.9]
    for actual, target in zip(result.answer.result["updated_cells"], expected):
        assert math.isclose(actual, target)


def test_advection_lax_friedrichs_step(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("advection lax friedrichs step cells 1 2 3 velocity 1 dt 0.1 dx 1 alpha 1")
    assert result.ok
    expected = [1.2, 1.9, 2.9]
    for actual, target in zip(result.answer.result["updated_cells"], expected):
        assert math.isclose(actual, target)


def test_conservative_update_from_fluxes(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("conservative update cells 1 2 3 fluxes 0 1 2 3 dt 0.1 dx 1")
    assert result.ok
    expected = [0.9, 1.9, 2.9]
    for actual, target in zip(result.answer.result["updated_cells"], expected):
        assert math.isclose(actual, target)


def test_conservation_check(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("conservation check old 1 2 3 new 1.2 1.9 2.9")
    assert result.ok
    assert result.answer.result["conserved"] is True


def test_boundedness_check(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("boundedness check old 1 2 3 new 1.2 1.9 2.9")
    assert result.ok
    assert result.answer.result["bounded"] is True


def test_total_variation(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("total variation cells 1 3 2 4")
    assert result.ok
    assert math.isclose(result.answer.result["tv"], 5.0)


def test_diffusion_face_flux(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("diffusion face flux conductivity 2 left 5 right 1 dx 0.5")
    assert result.ok
    assert math.isclose(result.answer.result["flux"], 16.0)


def test_diffusion_explicit_step(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("diffusion explicit step cells 1 2 3 conductivity 1 dt 0.1 dx 1")
    assert result.ok
    expected = [1.3, 2.0, 2.7]
    for actual, target in zip(result.answer.result["updated_cells"], expected):
        assert math.isclose(actual, target)
    assert result.answer.result["stable"] is True


def test_source_explicit_step(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("source explicit step cells 1 2 3 source 0.5 dt 0.2")
    assert result.ok
    expected = [1.1, 2.1, 3.1]
    for actual, target in zip(result.answer.result["updated_cells"], expected):
        assert math.isclose(actual, target)


def test_minmod_slope(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("minmod slope left -1 center 2 right 4")
    assert result.ok
    assert math.isclose(result.answer.result["slope"], 2.0)


def test_muscl_interface_reconstruction(expert: FiniteVolumeMethodsExpert) -> None:
    result = expert.run("muscl interface left 1 center 2 right 4 limiter minmod")
    assert result.ok
    assert math.isclose(result.answer.result["left_state"], 1.5)
    assert math.isclose(result.answer.result["right_state"], 2.5)
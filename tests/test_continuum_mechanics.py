"""Tests for the continuum mechanics expert."""

from __future__ import annotations

import math

from math_agent.expert import ContinuumMechanicsExpert


def test_define_continuum_mechanics() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("define continuum mechanics")
    assert result.ok
    assert "definition" in result.answer.result
    assert result.verified


def test_normal_stress() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("normal stress force 1000 area 0.01")
    assert result.ok
    assert math.isclose(result.answer.result["stress"], 100000)
    assert result.verified


def test_shear_stress() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("shear stress force 500 area 0.02")
    assert result.ok
    assert math.isclose(result.answer.result["shear_stress"], 25000)
    assert result.verified


def test_engineering_strain() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("engineering strain original 10 final 10.5")
    assert result.ok
    assert math.isclose(result.answer.result["strain"], 0.05)
    assert result.verified


def test_true_strain() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("true strain original 10 final 10.5")
    assert result.ok
    assert math.isclose(result.answer.result["true_strain"], math.log(1.05))
    assert result.verified


def test_volumetric_strain() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("volumetric strain initial volume 100 final volume 103")
    assert result.ok
    assert math.isclose(result.answer.result["volumetric_strain"], 0.03)
    assert result.verified


def test_hooke_stress() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("hooke stress young 200000000000 strain 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["stress"], 200000000)
    assert result.verified


def test_hooke_strain() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("hooke strain stress 200000000 young 200000000000")
    assert result.ok
    assert math.isclose(result.answer.result["strain"], 0.001)
    assert result.verified


def test_young_modulus() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("young modulus stress 200000000 strain 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["young_modulus"], 200000000000)
    assert result.verified


def test_shear_modulus() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("shear modulus shear stress 50000000 shear strain 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["shear_modulus"], 50000000000)
    assert result.verified


def test_bulk_modulus() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("bulk modulus pressure 1000000 volumetric strain 0.0005")
    assert result.ok
    assert math.isclose(result.answer.result["bulk_modulus"], 2000000000)
    assert result.verified


def test_poisson_ratio() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("poisson lateral strain -0.0003 axial strain 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["poisson_ratio"], 0.3)
    assert result.verified


def test_lame_parameters() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("lame parameters young 200000000000 poisson 0.3")
    assert result.ok
    assert "lambda" in result.answer.result
    assert "mu" in result.answer.result
    assert result.verified


def test_principal_stress() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("principal stress sx 100 sy 50 txy 25")
    assert result.ok
    assert result.answer.result["sigma_1"] > result.answer.result["sigma_2"]
    assert result.verified


def test_max_shear_stress() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("max shear stress sx 100 sy 50 txy 25")
    assert result.ok
    assert math.isclose(result.answer.result["max_shear_stress"], math.sqrt(25**2 + 25**2))
    assert result.verified


def test_von_mises_plane_stress() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("von mises plane stress sx 100 sy 50 txy 25")
    assert result.ok
    expected = math.sqrt(100**2 - 100 * 50 + 50**2 + 3 * 25**2)
    assert math.isclose(result.answer.result["von_mises"], expected)
    assert result.verified


def test_hydrostatic_pressure() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("hydrostatic pressure density 1000 gravity 9.81 depth 10")
    assert result.ok
    assert math.isclose(result.answer.result["pressure"], 98100)
    assert result.verified


def test_reynolds_number() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("reynolds density 1000 velocity 2 length 0.5 viscosity 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["reynolds_number"], 1000000)
    assert result.answer.result["regime"] == "turbulent"
    assert result.verified


def test_continuity_incompressible() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("continuity incompressible area1 2 velocity1 3 area2 1")
    assert result.ok
    assert math.isclose(result.answer.result["velocity2"], 6)
    assert math.isclose(result.answer.result["flow_rate"], 6)
    assert result.verified


def test_strain_energy_density() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("strain energy density stress 200000000 strain 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["energy_density"], 100000)
    assert result.verified


def test_traction_vector() -> None:
    expert = ContinuumMechanicsExpert()
    result = expert.run("traction stress xx 10 xy 3 yx 3 yy 5 normal 1 0")
    assert result.ok
    assert result.answer.result["traction"] == [10.0, 3.0]
    assert result.verified

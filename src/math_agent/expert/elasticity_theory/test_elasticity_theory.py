"""Tests for the Elasticity Theory expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ElasticityTheoryExpert


@pytest.fixture()
def expert():
    return ElasticityTheoryExpert()


def test_define_elasticity_theory(expert):
    result = expert.run("define elasticity theory")
    assert result.ok
    assert "definition" in result.answer.result


def test_normal_stress(expert):
    result = expert.run("normal stress force 1000 area 0.01")
    assert result.ok
    assert result.answer.result["stress"] == 100000


def test_normal_strain(expert):
    result = expert.run("normal strain delta_length 0.002 length 1")
    assert result.ok
    assert result.answer.result["strain"] == 0.002


def test_young_modulus(expert):
    result = expert.run("young modulus stress 200000000 strain 0.001")
    assert result.ok
    assert result.answer.result["young"] == 200000000000


def test_hooke_stress_strain(expert):
    assert expert.run("hooke stress young 200000000000 strain 0.001").answer.result["stress"] == 200000000
    assert expert.run("hooke strain stress 200000000 young 200000000000").answer.result["strain"] == 0.001


def test_axial_deformation(expert):
    result = expert.run("axial deformation force 1000 length 2 area 0.01 young 200000000000")
    assert result.ok
    assert math.isclose(result.answer.result["deformation"], 1e-6)


def test_shear_stress_strain_modulus(expert):
    assert expert.run("shear stress force 500 area 0.01").answer.result["shear_stress"] == 50000
    assert expert.run("shear strain displacement 0.001 height 0.1").answer.result["shear_strain"] == 0.01
    assert expert.run("shear modulus shear_stress 50000 shear_strain 0.001").answer.result["shear"] == 50000000


def test_bulk_modulus_and_volume_change(expert):
    assert expert.run("bulk modulus pressure 1000000 volumetric_strain 0.0005").answer.result["bulk"] == 2000000000
    result = expert.run("volume change pressure 1000000 volume 1 bulk 2000000000")
    assert result.ok
    assert result.answer.result["delta_volume"] == -0.0005


def test_poisson_ratio(expert):
    result = expert.run("poisson lateral_strain -0.0003 axial_strain 0.001")
    assert result.ok
    assert math.isclose(result.answer.result["poisson"], 0.3)


def test_modulus_relationships(expert):
    assert expert.run("young from shear poisson shear 80000000000 poisson 0.25").answer.result["young"] == 200000000000
    assert expert.run("bulk from young poisson young 200000000000 poisson 0.25").answer.result["bulk"] == 133333333333.33333
    assert expert.run("shear from young poisson young 200000000000 poisson 0.25").answer.result["shear"] == 80000000000


def test_strain_energy(expert):
    assert expert.run("strain energy density stress 200000000 strain 0.001").answer.result["energy_density"] == 100000
    assert expert.run("axial strain energy force 1000 deformation 0.002").answer.result["energy"] == 1


def test_thermal_strain_stress(expert):
    assert expert.run("thermal strain alpha 0.000012 delta_temp 50").answer.result["thermal_strain"] == 0.0006
    assert expert.run("thermal stress young 200000000000 alpha 0.000012 delta_temp 50").answer.result["stress"] == 120000000


def test_wave_speeds(expert):
    long_result = expert.run("longitudinal wave speed young 200000000000 density 7850")
    shear_result = expert.run("shear wave speed shear 80000000000 density 7850")
    assert long_result.ok
    assert shear_result.ok
    assert long_result.answer.result["speed"] > 0
    assert shear_result.answer.result["speed"] > 0


def test_torsion(expert):
    assert expert.run("torsion shear stress torque 100 radius 0.05 polar_moment 1e-6").answer.result["shear_stress"] == 5000000
    result = expert.run("torsion angle torque 100 length 2 shear 80000000000 polar_moment 1e-6")
    assert result.ok
    assert math.isclose(result.answer.result["angle_rad"], 0.0025)


def test_elastic_limit_check(expert):
    result = expert.run("elastic check stress 200000000 yield 250000000")
    assert result.ok
    assert result.answer.result["elastic"] is True
    assert result.answer.result["margin"] == 50000000
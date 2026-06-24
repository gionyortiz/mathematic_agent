"""Tests for the Electromagnetism Mathematics expert."""

from __future__ import annotations

import math

import pytest

from math_agent.expert import ElectromagnetismMathematicsExpert


@pytest.fixture()
def expert():
    return ElectromagnetismMathematicsExpert()


def test_definition(expert):
    result = expert.run("define electromagnetism mathematics")
    assert result.ok
    assert "electromagnet" in result.answer.result["definition"].lower()


def test_coulomb_force(expert):
    result = expert.run("coulomb force q1 1e-6 q2 2e-6 r 0.5")
    assert result.ok
    expected = expert.K_E * abs(1e-6 * 2e-6) / 0.5 ** 2
    assert math.isclose(result.answer.result["force"], expected, rel_tol=1e-9)


def test_electric_field_point_charge(expert):
    result = expert.run("electric field point charge q 1e-6 r 0.5")
    assert result.ok
    expected = expert.K_E * 1e-6 / 0.5 ** 2
    assert math.isclose(result.answer.result["electric_field"], expected, rel_tol=1e-9)


def test_electric_potential_point_charge(expert):
    result = expert.run("electric potential point charge q 1e-6 r 0.5")
    assert result.ok
    expected = expert.K_E * 1e-6 / 0.5
    assert math.isclose(result.answer.result["potential"], expected, rel_tol=1e-9)


def test_electric_potential_energy(expert):
    result = expert.run("electric potential energy q1 1e-6 q2 2e-6 r 0.5")
    assert result.ok
    expected = expert.K_E * 1e-6 * 2e-6 / 0.5
    assert math.isclose(result.answer.result["energy"], expected, rel_tol=1e-9)


def test_capacitance_from_charge_voltage(expert):
    result = expert.run("capacitance charge voltage q 0.002 v 5")
    assert result.ok
    assert math.isclose(result.answer.result["capacitance"], 0.002 / 5, rel_tol=1e-12)


def test_capacitor_energy(expert):
    result = expert.run("capacitor energy c 0.001 v 12")
    assert result.ok
    assert math.isclose(result.answer.result["energy"], 0.5 * 0.001 * 144, rel_tol=1e-12)


def test_parallel_plate_capacitance(expert):
    result = expert.run("parallel plate capacitance area 0.01 separation 0.001 relative_permittivity 1")
    assert result.ok
    expected = expert.EPSILON_0 * 0.01 / 0.001
    assert math.isclose(result.answer.result["capacitance"], expected, rel_tol=1e-12)


def test_ohms_law_voltage(expert):
    result = expert.run("ohms law voltage current 2 resistance 5")
    assert result.ok
    assert result.answer.result["voltage"] == 10


def test_ohms_law_current(expert):
    result = expert.run("ohms law current voltage 10 resistance 5")
    assert result.ok
    assert result.answer.result["current"] == 2


def test_ohms_law_resistance(expert):
    result = expert.run("ohms law resistance voltage 10 current 2")
    assert result.ok
    assert result.answer.result["resistance"] == 5


def test_electric_power(expert):
    result = expert.run("electric power voltage 10 current 2")
    assert result.ok
    assert result.answer.result["power"] == 20


def test_resistance_from_resistivity(expert):
    result = expert.run("resistance resistivity 1.68e-8 length 2 area 1e-6")
    assert result.ok
    expected = 1.68e-8 * 2 / 1e-6
    assert math.isclose(result.answer.result["resistance"], expected, rel_tol=1e-12)


def test_series_resistance(expert):
    result = expert.run("series resistance values 1 2 3")
    assert result.ok
    assert result.answer.result["resistance"] == 6


def test_parallel_resistance(expert):
    result = expert.run("parallel resistance values 2 3 6")
    assert result.ok
    expected = 1 / (1 / 2 + 1 / 3 + 1 / 6)
    assert math.isclose(result.answer.result["resistance"], expected, rel_tol=1e-12)


def test_magnetic_force(expert):
    result = expert.run("magnetic force charge q 1e-6 speed 1000 b 0.2 angle 90")
    assert result.ok
    expected = 1e-6 * 1000 * 0.2 * 1.0
    assert math.isclose(result.answer.result["force"], expected, rel_tol=1e-12)


def test_lorentz_force(expert):
    result = expert.run("lorentz force q 1 vx 1 vy 0 vz 0 ex 0 ey 1 ez 0 bx 0 by 0 bz 1")
    assert result.ok
    assert result.answer.result["force"] == [0, 0, 0]


def test_wire_magnetic_field(expert):
    result = expert.run("wire magnetic field current 10 radius 0.05")
    assert result.ok
    expected = expert.MU_0 * 10 / (2 * math.pi * 0.05)
    assert math.isclose(result.answer.result["magnetic_field"], expected, rel_tol=1e-12)


def test_solenoid_magnetic_field(expert):
    result = expert.run("solenoid magnetic field turns 1000 length 0.5 current 2")
    assert result.ok
    expected = expert.MU_0 * (1000 / 0.5) * 2
    assert math.isclose(result.answer.result["magnetic_field"], expected, rel_tol=1e-12)


def test_magnetic_flux(expert):
    result = expert.run("magnetic flux b 0.5 area 0.2 angle 60")
    assert result.ok
    expected = 0.5 * 0.2 * math.cos(math.radians(60))
    assert math.isclose(result.answer.result["flux"], expected, rel_tol=1e-12)


def test_faraday_emf(expert):
    result = expert.run("faraday emf turns 100 dflux_dt -0.01")
    assert result.ok
    assert math.isclose(result.answer.result["emf"], 1.0, rel_tol=1e-12)


def test_inductor_voltage(expert):
    result = expert.run("inductor voltage inductance 0.5 di_dt 4")
    assert result.ok
    assert math.isclose(result.answer.result["voltage"], 2.0, rel_tol=1e-12)


def test_inductor_energy(expert):
    result = expert.run("inductor energy inductance 0.5 current 4")
    assert result.ok
    assert math.isclose(result.answer.result["energy"], 4.0, rel_tol=1e-12)


def test_wave_speed(expert):
    result = expert.run("wave speed epsilon_r 1 mu_r 1")
    assert result.ok
    assert math.isclose(result.answer.result["speed"], expert.C, rel_tol=1e-12)


def test_wavelength_from_frequency(expert):
    result = expert.run("wavelength frequency frequency 1e9")
    assert result.ok
    assert math.isclose(result.answer.result["wavelength"], expert.C / 1e9, rel_tol=1e-12)


def test_photon_energy(expert):
    result = expert.run("photon energy frequency 5e14")
    assert result.ok
    expected = expert.H * 5e14
    assert math.isclose(result.answer.result["energy_joules"], expected, rel_tol=1e-12)
    assert math.isclose(result.answer.result["energy_ev"], expected / expert.E_CHARGE, rel_tol=1e-12)


def test_electric_energy_density(expert):
    result = expert.run("electric energy density e 1000")
    assert result.ok
    expected = 0.5 * expert.EPSILON_0 * 1000 ** 2
    assert math.isclose(result.answer.result["energy_density"], expected, rel_tol=1e-12)


def test_magnetic_energy_density(expert):
    result = expert.run("magnetic energy density b 0.01")
    assert result.ok
    expected = 0.01 ** 2 / (2 * expert.MU_0)
    assert math.isclose(result.answer.result["energy_density"], expected, rel_tol=1e-12)


def test_poynting_magnitude(expert):
    result = expert.run("poynting magnitude e 1000 b 0.003")
    assert result.ok
    expected = abs(1000 * 0.003) / expert.MU_0
    assert math.isclose(result.answer.result["poynting"], expected, rel_tol=1e-12)

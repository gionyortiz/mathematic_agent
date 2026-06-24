"""Focused tests for the celestial_mechanics expert package."""

from __future__ import annotations

import math

from math_agent.expert.celestial_mechanics.expert import CelestialMechanicsExpert


def test_define_celestial_mechanics() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("define celestial mechanics")
    assert result.ok
    assert "definition" in result.answer.result


def test_gravitational_force() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("gravitational force m1 5.972e24 m2 1000 distance 7000000")
    assert result.ok
    expected = expert.G * 5.972e24 * 1000 / 7000000**2
    assert math.isclose(result.answer.result["force"], expected)


def test_standard_gravitational_parameter() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("standard gravitational parameter mass 5.972e24")
    assert result.ok
    assert math.isclose(result.answer.result["mu"], expert.G * 5.972e24)


def test_circular_velocity() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("circular velocity mu 3.986004418e14 radius 7000000")
    assert result.ok
    assert math.isclose(result.answer.result["velocity"], math.sqrt(3.986004418e14 / 7000000))


def test_escape_velocity() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("escape velocity mu 3.986004418e14 radius 7000000")
    assert result.ok
    assert math.isclose(result.answer.result["escape_velocity"], math.sqrt(2 * 3.986004418e14 / 7000000))


def test_orbital_period() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("orbital period mu 3.986004418e14 semi major axis 7000000")
    assert result.ok
    expected = 2 * math.pi * math.sqrt(7000000**3 / 3.986004418e14)
    assert math.isclose(result.answer.result["period"], expected)


def test_vis_viva() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("vis viva mu 3.986004418e14 radius 7000000 semi major axis 10000000")
    assert result.ok
    expected = math.sqrt(3.986004418e14 * (2 / 7000000 - 1 / 10000000))
    assert math.isclose(result.answer.result["velocity"], expected)


def test_specific_orbital_energy() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("specific orbital energy mu 3.986004418e14 semi major axis 10000000")
    assert result.ok
    expected = -3.986004418e14 / (2 * 10000000)
    assert math.isclose(result.answer.result["specific_energy"], expected)


def test_specific_angular_momentum() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("angular momentum mu 3.986004418e14 semi major axis 10000000 eccentricity 0.2")
    assert result.ok
    expected = math.sqrt(3.986004418e14 * 10000000 * (1 - 0.2**2))
    assert math.isclose(result.answer.result["specific_angular_momentum"], expected)


def test_periapsis_apoapsis() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("periapsis apoapsis semi major axis 10000000 eccentricity 0.2")
    assert result.ok
    assert result.answer.result["periapsis"] == 8000000
    assert result.answer.result["apoapsis"] == 12000000


def test_eccentricity_from_apsides() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("eccentricity from apsides periapsis 8000000 apoapsis 12000000")
    assert result.ok
    assert math.isclose(result.answer.result["eccentricity"], 0.2)
    assert result.answer.result["semi_major_axis"] == 10000000


def test_barycenter() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("barycenter distance separation 384400000 m1 5.972e24 m2 7.348e22")
    assert result.ok
    assert result.answer.result["distance_from_m1"] > 0


def test_hill_sphere() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("hill sphere semi major axis 149600000000 planet mass 5.972e24 star mass 1.989e30")
    assert result.ok
    assert result.answer.result["hill_radius"] > 0


def test_roche_limit() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("roche limit primary radius 6371000 primary density 5515 satellite density 3340")
    assert result.ok
    assert result.answer.result["roche_limit"] > 0


def test_synodic_period() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("synodic period period1 365.25 period2 687")
    assert result.ok
    expected = 1 / abs(1 / 365.25 - 1 / 687)
    assert math.isclose(result.answer.result["synodic_period"], expected)


def test_orbital_resonance() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("orbital resonance period1 2 period2 3")
    assert result.ok
    assert result.answer.result["period_ratio"] == 1.5
    assert result.answer.result["simple_ratio"] == "3:2"


def test_reduced_mass() -> None:
    expert = CelestialMechanicsExpert()
    result = expert.run("reduced mass m1 5.972e24 m2 7.348e22")
    assert result.ok
    expected = 5.972e24 * 7.348e22 / (5.972e24 + 7.348e22)
    assert math.isclose(result.answer.result["reduced_mass"], expected)

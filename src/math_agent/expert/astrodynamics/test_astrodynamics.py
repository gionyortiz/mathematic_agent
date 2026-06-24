"""Focused tests for the astrodynamics expert package."""

from __future__ import annotations

import math

from math_agent.expert.astrodynamics.expert import AstrodynamicsExpert


def test_leo_velocity() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("leo velocity altitude 400000")
    assert result.ok
    expected = math.sqrt(expert.EARTH_MU / (expert.EARTH_RADIUS + 400000))
    assert math.isclose(result.answer.result["velocity"], expected)


def test_circular_velocity() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("circular velocity radius 6771000 mu 3.986004418e14")
    assert result.ok
    expected = math.sqrt(3.986004418e14 / 6771000)
    assert math.isclose(result.answer.result["velocity"], expected)


def test_escape_velocity() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("escape velocity radius 6771000 mu 3.986004418e14")
    assert result.ok
    expected = math.sqrt(2 * 3.986004418e14 / 6771000)
    assert math.isclose(result.answer.result["escape_velocity"], expected)


def test_orbital_period() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("orbital period radius 6771000 mu 3.986004418e14")
    assert result.ok
    expected = 2 * math.pi * math.sqrt(6771000**3 / 3.986004418e14)
    assert math.isclose(result.answer.result["period"], expected)


def test_mean_motion() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("mean motion semi major axis 7000000 mu 3.986004418e14")
    assert result.ok
    expected = math.sqrt(3.986004418e14 / 7000000**3)
    assert math.isclose(result.answer.result["mean_motion"], expected)


def test_vis_viva() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("vis viva radius 7000000 semi major axis 10000000 mu 3.986004418e14")
    assert result.ok
    expected = math.sqrt(3.986004418e14 * (2 / 7000000 - 1 / 10000000))
    assert math.isclose(result.answer.result["velocity"], expected)


def test_specific_energy() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("specific orbital energy semi major axis 10000000 mu 3.986004418e14")
    assert result.ok
    expected = -3.986004418e14 / (2 * 10000000)
    assert math.isclose(result.answer.result["specific_energy"], expected)


def test_hohmann_transfer() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("hohmann transfer r1 7000000 r2 42164000 mu 3.986004418e14")
    assert result.ok
    assert result.answer.result["total_delta_v"] > 0


def test_hohmann_time() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("hohmann time r1 7000000 r2 42164000 mu 3.986004418e14")
    assert result.ok
    assert result.answer.result["transfer_time"] > 0


def test_synodic_period() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("synodic period period1 365.25 period2 687")
    assert result.ok
    expected = 1 / abs(1 / 365.25 - 1 / 687)
    assert math.isclose(result.answer.result["synodic_period"], expected)


def test_periapsis_apoapsis() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("periapsis apoapsis semi major axis 10000000 eccentricity 0.2")
    assert result.ok
    assert result.answer.result["periapsis"] == 8000000
    assert result.answer.result["apoapsis"] == 12000000


def test_rocket_equation() -> None:
    expert = AstrodynamicsExpert()
    result = expert.run("rocket equation delta v 9400 isp 450 initial mass 100000")
    assert result.ok
    assert result.answer.result["final_mass"] > 0
    assert result.answer.result["propellant_mass"] > 0

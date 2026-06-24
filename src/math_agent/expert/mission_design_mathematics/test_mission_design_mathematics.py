"""Tests for Mission Design Mathematics expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.mission_design_mathematics.expert import MissionDesignMathematicsExpert


@pytest.fixture
def expert() -> MissionDesignMathematicsExpert:
    return MissionDesignMathematicsExpert()


def test_definition(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("define mission design mathematics")
    assert result.ok
    assert result.verified
    assert result.answer.result["topic"] == "mission_design_mathematics"


def test_delta_v_budget(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("delta v budget burns 1 2 3 margin 0.5")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["total_delta_v"], 6.5)


def test_mass_ratio(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("mass ratio delta_v 9400 isp 450")
    expected = math.exp(9400.0 / (450.0 * MissionDesignMathematicsExpert.G0))
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["mass_ratio"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_propellant_fraction(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("propellant fraction delta_v 9400 isp 450")
    mr = math.exp(9400.0 / (450.0 * MissionDesignMathematicsExpert.G0))
    expected = 1.0 - 1.0 / mr
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["propellant_fraction"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_c3_from_vinf(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("c3 from v_inf 3")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["c3"], 9.0)


def test_vinf_from_c3(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("v_inf from c3 16")
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["v_inf"], 4.0)


def test_launch_window_synodic(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("launch window period1 365.25 period2 687")
    expected = 1.0 / abs((1.0 / 365.25) - (1.0 / 687.0))
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["synodic_period"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_hohmann_transfer_time(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("hohmann time r1 7000000 r2 42164000 mu 3.986004418e14")
    a_t = 0.5 * (7000000.0 + 42164000.0)
    expected = math.pi * math.sqrt((a_t ** 3) / 3.986004418e14)
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["transfer_time"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_hohmann_transfer_delta_v(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("hohmann transfer delta v r1 7000000 r2 42164000 mu 3.986004418e14")
    r1 = 7000000.0
    r2 = 42164000.0
    mu = 3.986004418e14
    a_t = 0.5 * (r1 + r2)
    v1 = math.sqrt(mu / r1)
    v2 = math.sqrt(mu / r2)
    vt1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a_t))
    vt2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a_t))
    expected = abs(vt1 - v1) + abs(v2 - vt2)
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["total_delta_v"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_phase_angle_hohmann(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("phase angle transfer_time 100 period_target 365")
    expected = (180.0 - 360.0 * (100.0 / 365.0) + 360.0) % 360.0
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["phase_angle_deg"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_plane_change_delta_v(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("plane change delta_i 10 v 7800")
    expected = 2.0 * 7800.0 * math.sin(math.radians(10.0) / 2.0)
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["delta_v"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_escape_excess_speed(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("escape excess departure_speed 12000 escape_speed 11000")
    expected = math.sqrt(12000.0 ** 2 - 11000.0 ** 2)
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["v_inf"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_departure_speed_from_vinf(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("departure speed v_inf 3000 escape_speed 11000")
    expected = math.sqrt(3000.0 ** 2 + 11000.0 ** 2)
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["departure_speed"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_sphere_of_influence(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("sphere of influence a 149600000000 m_planet 5.972e24 m_sun 1.989e30")
    expected = 149600000000.0 * ((5.972e24 / 1.989e30) ** (2.0 / 5.0))
    assert result.ok
    assert result.verified
    assert math.isclose(result.answer.result["r_soi"], expected, rel_tol=1e-8, abs_tol=1e-8)


def test_invalid_query(expert: MissionDesignMathematicsExpert) -> None:
    result = expert.run("nonsense mission query")
    assert result.ok
    assert not result.verified

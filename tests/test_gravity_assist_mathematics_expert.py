"""Tests for Gravity Assist Mathematics expert."""

from __future__ import annotations

import math

import pytest

from src.math_agent.expert.gravity_assist_mathematics.expert import (
    GravityAssistMathematicsAnswer,
    GravityAssistMathematicsExpert,
)


@pytest.fixture
def expert() -> GravityAssistMathematicsExpert:
    return GravityAssistMathematicsExpert()


def test_can_handle_queries(expert: GravityAssistMathematicsExpert) -> None:
    assert expert.can_handle("gravity assist turn angle") > 0.0
    assert expert.can_handle("flyby v_inf analysis") > 0.0
    assert expert.can_handle("group theory quotient") == 0.0


def test_turn_angle_from_e(expert: GravityAssistMathematicsExpert) -> None:
    problem = expert.parse("turn angle from eccentricity e 2")
    assert problem["kind"] == "turn_angle_from_e"
    answer, _ = expert.solve(problem)
    assert isinstance(answer, GravityAssistMathematicsAnswer)
    expected = 2.0 * math.asin(0.5)
    assert math.isclose(answer.result["delta_rad"], expected, rel_tol=1e-9, abs_tol=1e-9)


def test_verify_turn_angle(expert: GravityAssistMathematicsExpert) -> None:
    problem = expert.parse("turn angle from eccentricity e 2.5")
    answer, _ = expert.solve(problem)
    ok, confidence = expert.verify(problem, answer)
    assert ok
    assert confidence > 0.0


def test_eccentricity_from_rp_vinf_mu(expert: GravityAssistMathematicsExpert) -> None:
    query = "eccentricity from periapsis radius 7000000 v_inf 4000 mu 3.986004418e14"
    problem = expert.parse(query)
    answer, _ = expert.solve(problem)
    expected = 1.0 + (7_000_000.0 * 4000.0 * 4000.0) / 3.986004418e14
    assert math.isclose(answer.result["e"], expected, rel_tol=1e-9, abs_tol=1e-9)


def test_periapsis_speed(expert: GravityAssistMathematicsExpert) -> None:
    query = "periapsis speed from v_inf 4000 rp 7000000 mu 3.986004418e14"
    problem = expert.parse(query)
    answer, _ = expert.solve(problem)
    expected = math.sqrt(4000.0 * 4000.0 + 2.0 * 3.986004418e14 / 7_000_000.0)
    assert math.isclose(answer.result["v_p"], expected, rel_tol=1e-9, abs_tol=1e-9)


def test_heliocentric_speed_bounds(expert: GravityAssistMathematicsExpert) -> None:
    problem = expert.parse("heliocentric speed bounds with planet speed 30000 and v_inf 6000")
    answer, _ = expert.solve(problem)
    assert answer.result["v_out_max"] == 36000
    assert answer.result["v_out_min"] == 24000


def test_leading_trailing_effect(expert: GravityAssistMathematicsExpert) -> None:
    problem = expert.parse("leading vs trailing flyby effect")
    answer, _ = expert.solve(problem)
    assert "decrease" in answer.result["leading_side"]
    assert "increase" in answer.result["trailing_side"]


def test_relevant_knowledge(expert: GravityAssistMathematicsExpert) -> None:
    problem = expert.parse("turn angle from eccentricity e 2")
    notes = expert.relevant_knowledge(problem)
    assert len(notes) >= 1


def test_definition(expert: GravityAssistMathematicsExpert) -> None:
    problem = expert.parse("define gravity assist mathematics")
    answer, _ = expert.solve(problem)
    assert "gravity assist" in answer.result["definition"].lower()


def test_parse_failure(expert: GravityAssistMathematicsExpert) -> None:
    with pytest.raises(ValueError):
        expert.parse("integrate x squared")

"""Tests for the Geometric Topology expert."""

from __future__ import annotations

import pytest

from math_agent.expert import GeometricTopologyExpert


@pytest.fixture()
def expert() -> GeometricTopologyExpert:
    return GeometricTopologyExpert()


def test_definition(expert: GeometricTopologyExpert) -> None:
    result = expert.run("define geometric topology")
    assert result.ok
    assert "definition" in result.answer.result


def test_surface_euler_genus_conversions(expert: GeometricTopologyExpert) -> None:
    chi_result = expert.run("surface euler from genus g 2")
    assert chi_result.ok
    assert chi_result.answer.result["chi"] == -2

    genus_result = expert.run("surface genus from euler chi -2")
    assert genus_result.ok
    assert genus_result.answer.result["genus"] == 2


def test_torus_knot_crossing_number(expert: GeometricTopologyExpert) -> None:
    result = expert.run("torus knot crossing number p 3 q 5")
    assert result.ok
    assert result.answer.result["crossing_number"] == 10


def test_knot_vs_link_definition(expert: GeometricTopologyExpert) -> None:
    result = expert.run("knot vs link")
    assert result.ok
    assert "knot" in result.answer.result
    assert "link" in result.answer.result


def test_connected_sum_dehn_hyperbolic_definitions(expert: GeometricTopologyExpert) -> None:
    cs = expert.run("connected sum definition")
    assert cs.ok
    assert "definition" in cs.answer.result

    dehn = expert.run("dehn surgery definition")
    assert dehn.ok
    assert "definition" in dehn.answer.result

    hyp = expert.run("hyperbolic knot definition")
    assert hyp.ok
    assert "definition" in hyp.answer.result


def test_explanation_and_knowledge(expert: GeometricTopologyExpert) -> None:
    result = expert.run("surface euler from genus g 3")
    assert result.ok
    assert "Geometric Topology Expert Decision" in result.explanation
    assert result.knowledge
    assert any("euler" in note.lower() or "genus" in note.lower() for note in result.knowledge)

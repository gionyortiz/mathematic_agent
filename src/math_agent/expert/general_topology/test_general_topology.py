"""Tests for the General Topology expert."""

from __future__ import annotations

import pytest

from math_agent.expert import GeneralTopologyExpert


@pytest.fixture()
def expert() -> GeneralTopologyExpert:
    return GeneralTopologyExpert()


def test_definition(expert: GeneralTopologyExpert) -> None:
    result = expert.run("define topology")
    assert result.ok
    assert "definition" in result.answer.result


def test_open_and_closed_definitions(expert: GeneralTopologyExpert) -> None:
    open_result = expert.run("open set definition")
    assert open_result.ok
    assert "definition" in open_result.answer.result

    closed_result = expert.run("closed set definition")
    assert closed_result.ok
    assert "definition" in closed_result.answer.result


def test_closure_in_finite_topology(expert: GeneralTopologyExpert) -> None:
    query = "closure universe a,b,c topology empty ; a,b ; a,b,c set a"
    result = expert.run(query)
    assert result.ok
    assert result.answer.result["closure"] == ["a", "b", "c"]


def test_interior_in_finite_topology(expert: GeneralTopologyExpert) -> None:
    query = "interior universe a,b,c topology empty ; a,b ; a,b,c set a,b"
    result = expert.run(query)
    assert result.ok
    assert result.answer.result["interior"] == ["a", "b"]


def test_continuity_compact_connected_hausdorff(expert: GeneralTopologyExpert) -> None:
    continuity = expert.run("continuous map definition")
    assert continuity.ok
    assert "definition" in continuity.answer.result

    compactness = expert.run("compactness definition")
    assert compactness.ok
    assert "definition" in compactness.answer.result

    connectedness = expert.run("connectedness definition")
    assert connectedness.ok
    assert "definition" in connectedness.answer.result

    hausdorff = expert.run("hausdorff definition")
    assert hausdorff.ok
    assert "definition" in hausdorff.answer.result


def test_basis_and_homeomorphism_definitions(expert: GeneralTopologyExpert) -> None:
    basis = expert.run("basis definition")
    assert basis.ok
    assert "definition" in basis.answer.result

    homeomorphism = expert.run("homeomorphism definition")
    assert homeomorphism.ok
    assert "definition" in homeomorphism.answer.result


def test_explanation_and_knowledge(expert: GeneralTopologyExpert) -> None:
    result = expert.run("connectedness definition")
    assert result.ok
    assert "General Topology Expert Decision" in result.explanation
    assert result.knowledge
    assert any("connected" in item.lower() or "open" in item.lower() for item in result.knowledge)

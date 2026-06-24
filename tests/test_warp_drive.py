"""Tests for advanced theoretical physics expert (warp drive analysis)."""

import pytest

from math_agent import MathAgent


@pytest.fixture
def agent() -> MathAgent:
    """Provide a MathAgent instance."""
    return MathAgent()


def test_alcubierre_metric_analysis(agent: MathAgent) -> None:
    """Test Alcubierre metric tensor analysis."""
    result = agent.advanced_physics.run("analyze alcubierre metric for warp drive")
    assert result.ok is True
    assert "Alcubierre" in result.answer
    assert "metric" in result.answer.lower()


def test_negative_energy_analysis(agent: MathAgent) -> None:
    """Test negative energy density requirements."""
    result = agent.advanced_physics.run("calculate negative energy density requirements")
    assert result.ok is True
    assert "negative" in result.answer.lower() or "energy" in result.answer.lower()


def test_stability_analysis(agent: MathAgent) -> None:
    """Test Hawking radiation stability analysis."""
    result = agent.advanced_physics.run("analyze hawking radiation and stability")
    assert result.ok is True
    assert "hawking" in result.answer.lower() or "stability" in result.answer.lower()


def test_bubble_geometry_analysis(agent: MathAgent) -> None:
    """Test warp bubble contraction profile geometry."""
    result = agent.advanced_physics.run("describe bubble geometry and contraction")
    assert result.ok is True
    assert "bubble" in result.answer.lower() or "contraction" in result.answer.lower()


def test_warp_drive_overview(agent: MathAgent) -> None:
    """Test comprehensive warp drive overview."""
    result = agent.advanced_physics.run("warp drive overview and history")
    assert result.ok is True
    assert "warp" in result.answer.lower() or "alcubierre" in result.answer.lower()


def test_warp_drive_routing(agent: MathAgent) -> None:
    """Test that warp drive queries are routed correctly."""
    route = agent.classify("calculate warp drive metric")
    assert route["module"] == "advanced_physics"


def test_exotic_matter_query(agent: MathAgent) -> None:
    """Test exotic matter energy density query."""
    result = agent.advanced_physics.run("exotic matter negative energy requirements")
    assert result.ok is True
    assert "energy" in result.answer.lower()


def test_causality_concerns(agent: MathAgent) -> None:
    """Test causality and time machine concerns."""
    result = agent.advanced_physics.run("warp drive causality closed timelike curves")
    assert result.ok is True


def test_module_availability(agent: MathAgent) -> None:
    """Verify advanced_physics expert is available in agent."""
    assert hasattr(agent, "advanced_physics")
    assert agent.advanced_physics is not None
    assert callable(agent.advanced_physics.run)

"""Tests for NXQ magnetic warp and academic warp-theory routing."""

import pytest

from math_agent import MathAgent


@pytest.fixture
def agent() -> MathAgent:
    """Provide a MathAgent instance."""
    return MathAgent()


def test_alcubierre_metric_analysis(agent: MathAgent) -> None:
    """Academic expert should handle Alcubierre theory."""
    result = agent.academic_warp_theory.run("analyze alcubierre metric for warp drive")
    assert result.ok is True
    assert "alcubierre" in result.answer.lower() or "metric" in result.answer.lower()


def test_negative_energy_analysis(agent: MathAgent) -> None:
    """Academic expert should report negative-energy assumptions."""
    result = agent.academic_warp_theory.run("calculate negative energy density requirements")
    assert result.ok is True
    assert "negative" in result.answer.lower() or "energy" in result.answer.lower()


def test_stability_analysis(agent: MathAgent) -> None:
    """NXQ expert should answer magnetic-field architecture queries."""
    result = agent.advanced_physics.run("nxq magnetic warp field stability")
    assert result.ok is True
    assert "nxq" in result.answer.lower() or "magnetic" in result.answer.lower()


def test_bubble_geometry_analysis(agent: MathAgent) -> None:
    """NXQ expert should provide geometry references without exotic matter assumptions."""
    result = agent.advanced_physics.run("describe nxq bubble geometry and contraction")
    assert result.ok is True
    assert "geometry" in result.answer.lower() or "bubble" in result.answer.lower()


def test_warp_drive_overview(agent: MathAgent) -> None:
    """NXQ overview should state identity separation from Alcubierre propulsion assumptions."""
    result = agent.advanced_physics.run("nxq warp drive overview")
    assert result.ok is True
    assert "nxq" in result.answer.lower()


def test_warp_drive_routing(agent: MathAgent) -> None:
    """NXQ and academic theory should route to different modules."""
    nxq_route = agent.classify("calculate aurora warp coil field")
    academic_route = agent.classify("calculate alcubierre negative energy")
    assert nxq_route["module"] == "nxq_magnetic_warp_drive"
    assert academic_route["module"] == "academic_warp_theory"


def test_exotic_matter_query(agent: MathAgent) -> None:
    """Academic expert should retain exotic-matter discussion."""
    result = agent.academic_warp_theory.run("exotic matter negative energy requirements")
    assert result.ok is True
    assert "energy" in result.answer.lower()


def test_causality_concerns(agent: MathAgent) -> None:
    """Academic expert should cover causality discussions."""
    result = agent.academic_warp_theory.run("warp drive causality closed timelike curves")
    assert result.ok is True


def test_module_availability(agent: MathAgent) -> None:
    """Verify advanced_physics expert is available in agent."""
    assert hasattr(agent, "advanced_physics")
    assert agent.advanced_physics is not None
    assert callable(agent.advanced_physics.run)


def test_nxq_inductance_energy_analysis(agent: MathAgent) -> None:
    """NXQ expert should compute inductance and stored energy metrics."""
    result = agent.nxq_magnetic_warp_drive.run("nxq inductance and stored energy")
    assert result.ok is True
    ctx = result.context["analysis"]
    assert ctx["type"] == "inductance"
    assert ctx["single_coil_inductance_h"] > 0
    assert ctx["total_stored_energy_j"] > ctx["single_coil_stored_energy_j"] > 0


def test_nxq_discharge_dynamics(agent: MathAgent) -> None:
    """NXQ expert should produce RL discharge estimates."""
    result = agent.nxq_magnetic_warp_drive.run("nxq discharge time constant")
    assert result.ok is True
    ctx = result.context["analysis"]
    assert ctx["type"] == "discharge"
    assert ctx["time_constant_s"] > 0
    assert ctx["current_at_1tau_a"] < ctx["initial_current_a"]


def test_nxq_coupling_uniformity(agent: MathAgent) -> None:
    """NXQ expert should provide coupling and field uniformity diagnostics."""
    result = agent.nxq_magnetic_warp_drive.run("nxq multi-coil coupling uniformity")
    assert result.ok is True
    ctx = result.context["analysis"]
    assert ctx["type"] == "coupling"
    assert 0.0 <= ctx["nominal_coupling_coefficient"] < 1.0
    assert len(ctx["field_samples_t"]) == 5


def test_nxq_power_margin_and_thermal_losses(agent: MathAgent) -> None:
    """NXQ power and thermal analyses should expose margin/loss metrics."""
    p = agent.nxq_magnetic_warp_drive.run("nxq power budget").context["analysis"]
    t = agent.nxq_magnetic_warp_drive.run("nxq thermal cooling").context["analysis"]
    assert p["type"] == "power"
    assert "power_margin_gw" in p
    assert t["type"] == "thermal"
    assert t["dc_resistive_loss_mw"] >= 0

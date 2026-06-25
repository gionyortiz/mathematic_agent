"""Tests for NXQ magnetic warp and academic warp-theory routing."""

from pathlib import Path

import pytest

from math_agent import MathAgent
from math_agent.expert.advanced_physics.expert import NXQMagneticWarpDriveExpert, NXQWarpConfiguration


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


def test_nxq_analysis_contract_document_exists_with_required_sections() -> None:
    contract_path = Path(__file__).resolve().parents[1] / "docs" / "NXQ_ANALYSIS_CONTRACT.md"
    assert contract_path.exists() is True

    text = contract_path.read_text(encoding="utf-8")
    for required in (
        "# NXQ-Only Warp Analysis Contract",
        "## Model Identity Boundaries",
        "## Evidence Boundary",
        "## Required Analysis Sections",
        "NXQ MODEL",
        "CALCULATIONS",
        "ENGINEERING DIAGNOSTICS",
        "READINESS",
        "UNCERTAINTY",
        "REAL-WORLD STATUS",
    ):
        assert required in text


def test_nxq_model_identity_references_repository_contract(agent: MathAgent) -> None:
    result = agent.nxq_magnetic_warp_drive.run("nxq warp drive overview")
    identity = result.context

    assert identity["analysis_contract_path"] == "docs/NXQ_ANALYSIS_CONTRACT.md"
    assert identity["analysis_contract_sections"] == [
        "NXQ MODEL",
        "CALCULATIONS",
        "ENGINEERING DIAGNOSTICS",
        "READINESS",
        "UNCERTAINTY",
        "REAL-WORLD STATUS",
    ]
    assert "experimentally verified real-world status" in identity["evidence_boundary"].lower()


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


def test_nxq_transient_pulse_cycle_outputs(agent: MathAgent) -> None:
    """Transient pulse-cycle simulator should return required operational outputs."""
    pulse = agent.nxq_magnetic_warp_drive.run("nxq transient pulse cycle simulator").context["analysis"]
    assert pulse["type"] == "pulse_cycle"
    assert pulse["cycle_time_s"] > 0
    assert len(pulse["coil_current_ramp"]) >= 5
    assert pulse["magnetic_energy_per_pulse_j"] > 0
    assert pulse["dump_energy_j"] > 0
    assert "peak_thermal_load_w" in pulse
    assert "accumulated_heat_j" in pulse
    assert "cooldown_margin_w" in pulse
    assert "reactor_recharge_demand_w" in pulse
    assert pulse["safe_repeat_rate_limit_hz"] > 0
    assert "fault_flags" in pulse


def test_nxq_transient_pulse_cycle_fault_flags() -> None:
    """Constrained configuration should trigger thermal/power/stress fault flags."""
    constrained = NXQWarpConfiguration(
        available_power_w=2.0e8,
        thermal_peak_limit_w=1.0e7,
        max_accumulated_heat_j=1.0e8,
        structural_allowable_pa=1.0e7,
        target_recharge_time_s=30.0,
    )
    expert = NXQMagneticWarpDriveExpert(config=constrained)
    pulse = expert.run("nxq transient pulse cycle").context["analysis"]
    flags = pulse["fault_flags"]
    assert flags["any_fault"] is True
    assert any(flags[key] for key in ("thermal_limit_exceeded", "power_limit_exceeded", "stress_limit_exceeded"))


def test_nxq_mission_readiness_validator_outputs(agent: MathAgent) -> None:
    """Mission readiness validator should expose all required readiness dimensions."""
    readiness = agent.nxq_magnetic_warp_drive.run("nxq mission readiness validator").context["analysis"]
    assert readiness["type"] == "mission_readiness"
    assert readiness["readiness"] in {"READY", "LIMITED", "BLOCKED"}

    assessments = readiness["assessments"]
    required_keys = {
        "power_margin",
        "coil_stress",
        "thermal_accumulation",
        "cooldown_capacity",
        "discharge_safety",
        "coupling_uniformity",
        "pulse_repeat_rate_limit",
        "alcubierre_geometry_reference",
    }
    assert required_keys.issubset(set(assessments))
    assert assessments["alcubierre_geometry_reference"]["math_only_reference"] is True


def test_nxq_mission_readiness_blocked_when_faulted() -> None:
    """Mission readiness should be BLOCKED when critical power/thermal/stress limits are violated."""
    constrained = NXQWarpConfiguration(
        available_power_w=2.0e8,
        thermal_peak_limit_w=1.0e7,
        max_accumulated_heat_j=1.0e8,
        structural_allowable_pa=1.0e7,
        target_recharge_time_s=30.0,
    )
    expert = NXQMagneticWarpDriveExpert(config=constrained)
    readiness = expert.run("nxq mission readiness validator").context["analysis"]
    assert readiness["readiness"] == "BLOCKED"
    assert readiness["fault_flags"]["any_fault"] is True


def test_nxq_mission_readiness_threshold_profiles_affect_threshold_set() -> None:
    """Different threshold profiles should produce distinct readiness threshold configurations."""
    expert = NXQMagneticWarpDriveExpert()
    conservative = expert.run("nxq mission readiness validator threshold profile conservative").context["analysis"]
    aggressive = expert.run("nxq mission readiness validator threshold profile aggressive").context["analysis"]

    assert conservative["threshold_profile"] == "conservative"
    assert aggressive["threshold_profile"] == "aggressive"
    assert conservative["thresholds"]["min_structural_safety_factor"] > aggressive["thresholds"]["min_structural_safety_factor"]
    assert conservative["thresholds"]["minimum_mission_repeat_rate_hz"] > aggressive["thresholds"]["minimum_mission_repeat_rate_hz"]


def test_nxq_parameter_overrides_apply_to_readiness_context() -> None:
    """run_with_overrides should apply custom parameters and expose them in context metadata."""
    expert = NXQMagneticWarpDriveExpert()
    result = expert.run_with_overrides(
        "nxq mission readiness validator",
        overrides={
            "coil_current": 1.3e7,
            "coil_radius": 15.0,
            "turn_count": 60000,
            "reactor_power": 2.4e10,
            "cooling_capacity": 8.5e9,
            "max_coil_temperature": 92.0,
            "stress_limit": 1.8e9,
            "repeat_rate_target": 0.0002,
        },
        threshold_profile="mission",
    )
    readiness = result.context["analysis"]
    overrides = result.context["override_system"]["applied_overrides"]

    assert readiness["type"] == "mission_readiness"
    assert overrides["current_a"] == 1.3e7
    assert overrides["turns_per_coil"] == 60000
    assert readiness["assessments"]["pulse_repeat_rate_limit"]["minimum_required_hz"] >= 0.0002


def test_nxq_parameter_overrides_reject_invalid_keys() -> None:
    """run_with_overrides should reject unsupported override keys."""
    expert = NXQMagneticWarpDriveExpert()
    with pytest.raises(ValueError, match="Unsupported override key"):
        expert.run_with_overrides("nxq mission readiness validator", overrides={"unknown": 1.0})


def test_nxq_scenario_comparison_outputs_required_fields() -> None:
    """Scenario comparison engine should provide side-by-side readiness and delta metrics."""
    expert = NXQMagneticWarpDriveExpert()
    comparison = expert.run_with_overrides(
        "nxq scenario comparison engine",
        overrides={
            "coil_current": 1.35e7,
            "reactor_power": 2.6e10,
            "cooling_capacity": 8.5e9,
            "stress_limit": 1.8e9,
        },
        threshold_profile="aggressive",
    ).context["analysis"]

    assert comparison["type"] == "scenario_comparison"
    assert comparison["baseline_readiness"] in {"READY", "LIMITED", "BLOCKED"}
    assert comparison["override_readiness"] in {"READY", "LIMITED", "BLOCKED"}
    for key in (
        "delta_power_margin_w",
        "delta_stress_margin",
        "delta_thermal_load_w",
        "delta_repeat_rate_limit_hz",
        "changed_fault_flags",
        "best_scenario",
        "worst_scenario",
    ):
        assert key in comparison


def test_nxq_scenario_comparison_detects_changed_fault_flags() -> None:
    """Strong overrides should alter fault flag state between baseline and override scenarios."""
    expert = NXQMagneticWarpDriveExpert()
    comparison = expert.run_with_overrides(
        "nxq scenario comparison engine",
        overrides={
            "coil_current": 3.0e6,
            "reactor_power": 5.0e10,
            "cooling_capacity": 2.0e10,
            "max_coil_temperature": 120.0,
        },
        threshold_profile="mission",
    ).context["analysis"]

    assert isinstance(comparison["changed_fault_flags"], dict)
    valid_flags = {
        "thermal_limit_exceeded",
        "accumulated_heat_exceeded",
        "power_limit_exceeded",
        "stress_limit_exceeded",
        "coil_temperature_exceeded",
        "any_fault",
    }
    assert set(comparison["changed_fault_flags"]).issubset(valid_flags)
    for transition in comparison["changed_fault_flags"].values():
        assert transition["baseline"] != transition["override"]


def test_nxq_auto_tuning_recommendation_outputs_required_fields() -> None:
    """Auto-tuning engine should return actionable recommendations and projected readiness."""
    expert = NXQMagneticWarpDriveExpert()
    tuning = expert.run_with_overrides(
        "nxq auto tuning recommendation engine",
        threshold_profile="mission",
    ).context["analysis"]

    assert tuning["type"] == "auto_tuning"
    assert tuning["current_readiness"] in {"READY", "LIMITED", "BLOCKED"}
    assert "recommended_coil_current_adjustment_a" in tuning
    assert "recommended_repeat_rate_reduction_hz" in tuning
    assert "recommended_cooling_increase_w" in tuning
    assert "recommended_reactor_power_increase_w" in tuning
    assert "recommended_stress_limit_margin_pa" in tuning
    assert "expected_readiness_improvement" in tuning
    assert "remaining_blockers" in tuning
    assert "recommended_overrides" in tuning


    def test_nxq_optimization_loop_analysis_returns_ranked_candidates() -> None:
        module = NXQMagneticWarpDriveExpertModule()
        result = module.run("nxq optimization loop")
        analysis = result.context["analysis"]

        assert analysis["type"] == "optimization_loop"
        assert analysis["threshold_profile"] == "mission"
        assert isinstance(analysis["candidate_configs"], list)
        assert len(analysis["candidate_configs"]) >= 3
        assert "best_candidate" in analysis
        assert "worst_candidate" in analysis
        assert isinstance(analysis["why_selected"], str) and len(analysis["why_selected"]) > 0

        best = analysis["best_candidate"]
        worst = analysis["worst_candidate"]
        assert best["readiness"] in {"READY", "LIMITED", "BLOCKED"}
        assert worst["readiness"] in {"READY", "LIMITED", "BLOCKED"}

        required = {
            "name",
            "readiness",
            "readiness_score",
            "power_margin_w",
            "thermal_margin_w",
            "stress_margin",
            "repeat_rate_margin_hz",
            "fault_count",
        }
        for candidate in analysis["candidate_configs"]:
            assert required.issubset(candidate.keys())

        scores = [item["readiness_score"] for item in analysis["candidate_configs"]]
        assert scores == sorted(scores, reverse=True)


    def test_nxq_optimization_loop_honors_overrides_and_profiles() -> None:
        module = NXQMagneticWarpDriveExpertModule()
        baseline = module.run("nxq optimization loop").context["analysis"]
        tuned = module.run_with_overrides(
            "nxq optimization loop",
            overrides={
                "coil_current": 1.1e7,
                "reactor_power": 2.4e10,
                "cooling_capacity": 3.4e10,
            },
            threshold_profile="aggressive",
        ).context["analysis"]

        assert tuned["threshold_profile"] == "aggressive"
        assert baseline["candidate_configs"][0]["name"] != ""
        assert tuned["best_candidate"]["readiness_score"] != baseline["best_candidate"]["readiness_score"]


def test_nxq_export_report_analysis_returns_combined_sections() -> None:
    module = NXQMagneticWarpDriveExpert()
    report = module.run_with_overrides(
        "nxq export report",
        overrides={
            "coil_current": 1.15e7,
            "reactor_power": 2.35e10,
            "cooling_capacity": 8.8e9,
        },
        threshold_profile="mission",
    ).context["analysis"]

    assert report["type"] == "export_report"
    assert report["active_profile"] == "mission"
    assert report["threshold_profile"] == "mission"
    assert report["mission_label"] == "mission"
    assert report["generated_at_utc"].endswith("Z")
    assert report["report_id"].startswith("nxq-")
    assert len(report["configuration_hash"]) == 12
    assert isinstance(report["applied_overrides"], dict)
    assert "readiness" in report
    assert "scenario_comparison" in report
    assert len(report["optimization_top_candidates"]) == 3
    assert "auto_tuning" in report
    assert report["json_filename"].startswith("nxq_mission_mission_")
    assert report["json_filename"].endswith(f"_{report['configuration_hash']}.json")
    assert report["markdown_filename"].startswith("nxq_mission_mission_")
    assert report["markdown_filename"].endswith(f"_{report['configuration_hash']}.md")
    assert report["markdown_report"].startswith("# NXQ Export Report")


def test_nxq_export_report_accepts_custom_mission_label_and_sanitizes_only_filenames() -> None:
    expert = NXQMagneticWarpDriveExpert()
    label = "L2 Relay: Δ-Phase #7 / Probe?"

    report = expert.run_with_overrides(
        "nxq export report",
        mission_label=label,
    ).context["analysis"]

    assert report["mission_label"] == label
    assert "l2-relay-phase-7-probe" in report["json_filename"]
    assert "l2-relay-phase-7-probe" in report["markdown_filename"]
    assert report["json_filename"].startswith("nxq_")
    assert report["markdown_filename"].startswith("nxq_")


def test_nxq_export_report_blank_mission_label_falls_back_to_derived_label() -> None:
    expert = NXQMagneticWarpDriveExpert()
    report = expert.run_with_overrides(
        "nxq export report mission readiness payload",
        mission_label="   ",
    ).context["analysis"]

    assert report["mission_label"] == "mission-readiness-payload"
    assert report["json_filename"].startswith("nxq_mission-readiness-payload_")


def test_nxq_export_report_long_unicode_label_is_preserved_and_filename_safe() -> None:
    expert = NXQMagneticWarpDriveExpert()
    long_unicode_label = "🚀" + ("Orbital Résumé Δ " * 20)

    report = expert.run_with_overrides(
        "nxq export report",
        mission_label=long_unicode_label,
    ).context["analysis"]

    assert report["mission_label"] == long_unicode_label.strip()
    assert len(report["json_filename"]) < 170
    assert "resume" in report["json_filename"]


def test_nxq_export_report_duplicate_exports_stay_valid() -> None:
    expert = NXQMagneticWarpDriveExpert()
    label = "Mission Alpha"
    first = expert.run_with_overrides("nxq export report", mission_label=label).context["analysis"]
    second = expert.run_with_overrides("nxq export report", mission_label=label).context["analysis"]

    assert first["mission_label"] == label
    assert second["mission_label"] == label
    assert first["json_filename"].startswith("nxq_mission-alpha_")
    assert second["json_filename"].startswith("nxq_mission-alpha_")
    assert first["report_id"].startswith("nxq-")
    assert second["report_id"].startswith("nxq-")


def test_nxq_equation_provenance_and_dimensional_validation_audit() -> None:
    expert = NXQMagneticWarpDriveExpert()
    audit = expert.run("nxq equation provenance and dimensional validation").context["analysis"]

    assert audit["type"] == "equation_audit"
    assert audit["summary"]["si_units_valid"] is True
    assert audit["summary"]["numerical_bounds_valid"] is True
    assert audit["summary"]["established_equation_count"] >= 4
    assert audit["summary"]["speculative_equation_count"] >= 1

    established = audit["established_electromagnetic_equations"]
    speculative = audit["speculative_nxq_spacetime_terms"]
    assert all(item["source_type"] == "established" for item in established)
    assert all(item["source_type"] == "speculative" for item in speculative)
    assert all(item["numerical_bounds"]["in_range"] is True for item in established + speculative)


def test_nxq_uncertainty_and_sensitivity_analysis_outputs_required_sections() -> None:
    expert = NXQMagneticWarpDriveExpert()
    analysis = expert.run("nxq uncertainty and sensitivity analysis").context["analysis"]

    assert analysis["type"] == "uncertainty_sensitivity"
    assert "measurement_uncertainty" in analysis
    assert "speculative_model_uncertainty" in analysis
    assert "readiness_stability" in analysis
    assert "sensitivity_rankings" in analysis
    assert "nominal_outcome" in analysis
    assert "best_case_outcome" in analysis
    assert "worst_case_outcome" in analysis
    assert "precision_sensitive_ready" in analysis
    assert "precision_warning" in analysis

    confidence = analysis["measurement_uncertainty"]["confidence_ranges"]
    for key in ("power_margin_w", "thermal_margin_w", "stress_margin", "repeat_rate_margin_hz"):
        assert key in confidence
        assert confidence[key]["min"] <= confidence[key]["max"]

    assert isinstance(analysis["sensitivity_rankings"], list)
    assert len(analysis["sensitivity_rankings"]) >= 3

    speculative = analysis["speculative_model_uncertainty"]
    assert "score_band_from_speculation" in speculative
    assert speculative["score_band_from_speculation"]["min"] <= speculative["score_band_from_speculation"]["max"]


def test_nxq_auto_tuning_projection_has_valid_readiness_states() -> None:
    """Projected readiness transition should stay within defined readiness classes."""
    expert = NXQMagneticWarpDriveExpert()
    tuning = expert.run_with_overrides(
        "nxq auto tuning recommendation engine",
        overrides={
            "coil_current": 1.4e7,
            "reactor_power": 2.2e10,
            "cooling_capacity": 8.5e9,
            "stress_limit": 1.8e9,
        },
        threshold_profile="aggressive",
    ).context["analysis"]

    transition = tuning["expected_readiness_improvement"]
    assert transition["from"] in {"READY", "LIMITED", "BLOCKED"}
    assert transition["to"] in {"READY", "LIMITED", "BLOCKED"}

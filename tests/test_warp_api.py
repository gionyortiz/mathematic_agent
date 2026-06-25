"""API tests for NXQ readiness routes."""

from fastapi.testclient import TestClient

from math_agent.api import app


client = TestClient(app)


def test_warp_drive_nxq_readiness_route_returns_summary() -> None:
    """Dedicated readiness route should expose normalized readiness summary fields."""
    response = client.post("/warp-drive/nxq/readiness", json={"query": "nxq mission readiness validator"})
    assert response.status_code == 200
    data = response.json()

    assert data["ok"] is True
    assert "readiness" in data
    readiness = data["readiness"]

    assert readiness["state"] in {"READY", "LIMITED", "BLOCKED"}
    assert readiness["threshold_profile"] in {"testbed", "conservative", "aggressive", "mission"}
    assert isinstance(readiness["blocking_factors"], list)
    assert isinstance(readiness["limiting_factors"], list)
    assert isinstance(readiness["fault_flags"], dict)


def test_warp_drive_nxq_readiness_route_default_query() -> None:
    """Route should default to readiness analysis even with empty query payload."""
    response = client.post("/warp-drive/nxq/readiness", json={"query": ""})
    assert response.status_code == 200
    data = response.json()

    assert data["context"]["analysis"]["type"] == "mission_readiness"
    assert data["readiness"]["state"] in {"READY", "LIMITED", "BLOCKED"}


def test_warp_drive_nxq_readiness_route_profile_override() -> None:
    """Route should respect explicit threshold profile selection."""
    response = client.post("/warp-drive/nxq/readiness", json={"profile": "aggressive"})
    assert response.status_code == 200
    data = response.json()

    assert data["readiness"]["threshold_profile"] == "aggressive"
    assert data["context"]["analysis"]["threshold_profile"] == "aggressive"


def test_warp_drive_nxq_readiness_route_rejects_invalid_profile() -> None:
    """Route should reject unknown threshold profile names."""
    response = client.post("/warp-drive/nxq/readiness", json={"profile": "unsafe"})
    assert response.status_code == 400


def test_warp_drive_nxq_route_accepts_parameter_overrides() -> None:
    """NXQ route should accept validated parameter overrides and expose them in context."""
    payload = {
        "query": "nxq mission readiness validator",
        "profile": "mission",
        "overrides": {
            "coil_current": 1.3e7,
            "coil_radius": 15.0,
            "turn_count": 60000,
            "reactor_power": 2.4e10,
            "cooling_capacity": 8.5e9,
            "max_coil_temperature": 92.0,
            "stress_limit": 1.8e9,
            "repeat_rate_target": 0.0002,
        },
    }
    response = client.post("/warp-drive/nxq", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["context"]["analysis_contract_path"] == "docs/NXQ_ANALYSIS_CONTRACT.md"
    assert data["context"]["override_system"]["applied_overrides"]["current_a"] == 1.3e7
    assert data["context"]["override_system"]["applied_overrides"]["turns_per_coil"] == 60000


def test_warp_drive_nxq_readiness_rejects_invalid_override_range() -> None:
    """Override validation should reject invalid values."""
    response = client.post(
        "/warp-drive/nxq/readiness",
        json={"overrides": {"coil_current": -5.0}},
    )
    assert response.status_code == 400


def test_warp_drive_nxq_compare_route_returns_comparison_summary() -> None:
    """Scenario comparison route should expose side-by-side comparison metrics."""
    response = client.post(
        "/warp-drive/nxq/compare",
        json={
            "profile": "aggressive",
            "overrides": {
                "coil_current": 1.4e7,
                "reactor_power": 2.8e10,
                "cooling_capacity": 9.0e9,
                "stress_limit": 1.9e9,
            },
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert data["ok"] is True
    assert data["context"]["analysis"]["type"] == "scenario_comparison"
    assert "comparison" in data
    summary = data["comparison"]

    assert summary["baseline_readiness"] in {"READY", "LIMITED", "BLOCKED"}
    assert summary["override_readiness"] in {"READY", "LIMITED", "BLOCKED"}
    assert isinstance(summary["changed_fault_flags"], dict)
    assert "best_scenario" in summary
    assert "worst_scenario" in summary


def test_warp_drive_nxq_autotune_route_returns_recommendations() -> None:
    """Auto-tuning route should return tuning recommendations and projected readiness transition."""
    response = client.post(
        "/warp-drive/nxq/autotune",
        json={
            "profile": "mission",
            "overrides": {
                "coil_current": 1.3e7,
                "reactor_power": 2.3e10,
            },
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert data["ok"] is True
    assert data["context"]["analysis"]["type"] == "auto_tuning"
    assert "recommendations" in data
    rec = data["recommendations"]

    assert "recommended_coil_current_adjustment_a" in rec
    assert "recommended_repeat_rate_reduction_hz" in rec
    assert "recommended_cooling_increase_w" in rec
    assert "recommended_reactor_power_increase_w" in rec
    assert "recommended_stress_limit_margin_pa" in rec
    assert rec["expected_readiness_improvement"]["from"] in {"READY", "LIMITED", "BLOCKED"}
    assert rec["expected_readiness_improvement"]["to"] in {"READY", "LIMITED", "BLOCKED"}


def test_warp_drive_nxq_optimize_route_returns_ranked_candidates() -> None:
    """Optimization route should return ranked candidate configurations and selection rationale."""
    response = client.post(
        "/warp-drive/nxq/optimize",
        json={
            "profile": "aggressive",
            "overrides": {
                "coil_current": 1.25e7,
                "reactor_power": 2.2e10,
            },
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert data["ok"] is True
    assert data["context"]["analysis"]["type"] == "optimization_loop"
    assert "optimization" in data
    opt = data["optimization"]

    assert len(opt["candidate_configs"]) >= 3
    assert opt["best_candidate"]["readiness"] in {"READY", "LIMITED", "BLOCKED"}
    assert opt["worst_candidate"]["readiness"] in {"READY", "LIMITED", "BLOCKED"}
    assert isinstance(opt["why_selected"], str) and len(opt["why_selected"]) > 0


def test_warp_drive_nxq_export_route_returns_report_payload() -> None:
    """Export route should return combined JSON and markdown report data."""
    response = client.post(
        "/warp-drive/nxq/export",
        json={
            "profile": "mission",
            "overrides": {
                "coil_current": 1.15e7,
                "reactor_power": 2.35e10,
                "cooling_capacity": 8.8e9,
            },
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert data["ok"] is True
    assert data["context"]["analysis"]["type"] == "export_report"
    assert "export" in data
    export = data["export"]

    assert export["active_profile"] == "mission"
    assert export["threshold_profile"] == "mission"
    assert export["mission_label"] == "mission"
    assert export["generated_at_utc"].endswith("Z")
    assert export["report_id"].startswith("nxq-")
    assert len(export["configuration_hash"]) == 12
    assert isinstance(export["applied_overrides"], dict)
    assert "readiness" in export
    assert "scenario_comparison" in export
    assert len(export["optimization_top_candidates"]) == 3
    assert export["json_filename"].startswith("nxq_mission_mission_")
    assert export["json_filename"].endswith(f"_{export['configuration_hash']}.json")
    assert export["markdown_filename"].startswith("nxq_mission_mission_")
    assert export["markdown_filename"].endswith(f"_{export['configuration_hash']}.md")
    assert export["markdown_report"].startswith("# NXQ Export Report")


def test_warp_drive_nxq_export_route_allows_custom_mission_label() -> None:
    response = client.post(
        "/warp-drive/nxq/export",
        json={
            "profile": "mission",
            "mission_label": "Deep Survey: Europa Δ / #12",
        },
    )
    assert response.status_code == 200
    data = response.json()

    export = data["export"]
    assert export["mission_label"] == "Deep Survey: Europa Δ / #12"
    assert "deep-survey-europa-12" in export["json_filename"]
    assert export["json_filename"].endswith(".json")


def test_warp_drive_nxq_route_supports_equation_audit_query() -> None:
    response = client.post(
        "/warp-drive/nxq",
        json={
            "query": "nxq equation provenance and dimensional validation",
            "profile": "mission",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["context"]["analysis"]["type"] == "equation_audit"
    assert data["context"]["analysis"]["summary"]["si_units_valid"] is True


def test_warp_drive_nxq_uncertainty_route_returns_required_summary() -> None:
    response = client.post(
        "/warp-drive/nxq/uncertainty",
        json={
            "profile": "mission",
            "overrides": {
                "coil_current": 1.2e7,
                "reactor_power": 2.2e10,
            },
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert data["context"]["analysis"]["type"] == "uncertainty_sensitivity"
    assert "uncertainty" in data
    summary = data["uncertainty"]

    assert "measurement_uncertainty" in summary
    assert "speculative_model_uncertainty" in summary
    assert "readiness_stability" in summary
    assert "sensitivity_rankings" in summary
    assert "nominal_outcome" in summary
    assert "best_case_outcome" in summary
    assert "worst_case_outcome" in summary
    assert "precision_sensitive_ready" in summary
    assert "precision_warning" in summary


def test_warp_drive_nxq_export_route_includes_equation_audit_section() -> None:
    response = client.post("/warp-drive/nxq/export", json={"profile": "mission"})
    assert response.status_code == 200
    data = response.json()
    export = data["export"]

    assert "equation_audit" in export
    assert export["equation_audit"]["type"] == "equation_audit"
    assert export["equation_audit"]["summary"]["si_units_valid"] is True

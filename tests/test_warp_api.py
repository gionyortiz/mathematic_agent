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
    assert data["context"]["override_system"]["applied_overrides"]["current_a"] == 1.3e7
    assert data["context"]["override_system"]["applied_overrides"]["turns_per_coil"] == 60000


def test_warp_drive_nxq_readiness_rejects_invalid_override_range() -> None:
    """Override validation should reject invalid values."""
    response = client.post(
        "/warp-drive/nxq/readiness",
        json={"overrides": {"coil_current": -5.0}},
    )
    assert response.status_code == 400

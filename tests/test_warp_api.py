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

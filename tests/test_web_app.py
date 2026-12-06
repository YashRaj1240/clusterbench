"""Smoke tests for ClusterBench FastAPI web studio endpoints."""

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from clusterbench.web import app  # noqa: E402


def test_web_health_summary_tasks_and_live_generation():
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "ClusterBench" in r_home.text

    r_sum = client.get("/api/summary")
    assert r_sum.status_code == 200

    r_tasks = client.get("/api/tasks")
    assert r_tasks.status_code == 200
    assert len(r_tasks.json()["tasks"]) >= 1

    for fam in ("analog_needle_reading", "telltale_color_counting", "temporal_state_delta"):
        r_gen = client.post(
            "/api/generate-sample",
            json={"family": fam, "difficulty": "hard", "seed": 2026, "inject_fault": True},
        )
        assert r_gen.status_code == 200
        body = r_gen.json()
        assert body["visibility_proof"]["passed"] is True
        assert body["image_data_url"].startswith("data:image/png;base64,")

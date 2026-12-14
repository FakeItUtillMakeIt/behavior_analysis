from __future__ import annotations

import pytest

from app import app


@pytest.fixture
def client():
    return app.test_client()


def test_legacy_scenarios_route_unchanged(client):
    body = client.get("/AI/realtime_analysis/v1/scenarios").get_json()
    assert body["statusCode"] == 0
    assert {s["scenario_type"] for s in body["result"]["scenarios"]} == {0, 1}


def test_new_routes_registered(client):
    assert client.post("/AI/video/security/heart").get_json()["statusCode"] == 1


def test_legacy_detect_requires_video(client):
    r = client.post("/AI/realtime_analysis/v1/detect", json={})
    assert r.status_code == 400
    assert r.get_json()["statusCode"] == 1


def test_legacy_stop_unknown_video(client):
    r = client.post("/AI/realtime_analysis/v1/stop", json={"video": "rtsp://nope"})
    assert r.status_code == 404
    assert r.get_json()["result"] == {}

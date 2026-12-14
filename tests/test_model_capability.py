from __future__ import annotations

import pytest

import security_api


@pytest.fixture
def client(monkeypatch):
    from flask import Flask

    class M:
        def __init__(self):
            self.added = []

        def add(self, spec):
            self.added.append(spec)
            return True, "任务已启动"

        def stop(self, tid, timeout=5.0):
            return True, "已停止"

        def query(self):
            return []

    class C:
        def snapshot(self):
            return {"alarm_tiem_interval": 5, "pipeConcurrency": 16}

        def update(self, patch):
            return True, ""

    manager = M()
    monkeypatch.setattr(security_api, "_manager", manager)
    monkeypatch.setattr(security_api, "_config", C())
    app = Flask(__name__)
    app.register_blueprint(security_api.security_bp)
    tc = app.test_client()
    tc.manager = manager
    return tc


def _names(monkeypatch, mapping):
    monkeypatch.setattr(security_api, "get_model_names", lambda engine: mapping.get(engine, {}))


def test_chlor_two_class_model_rejects_crystal(client, monkeypatch):
    _names(monkeypatch, {"chlor": {0: "fire", 1: "smoke"}})
    body = client.post("/AI/video/security/addUrl", json=[{
        "id": "c1", "streamUrl": "", "image": "/tmp/a.jpg", "algorithmCode": 5,
        "objectClassId": [0], "callBackUrl": "http://cb"}]).get_json()
    assert body["resultData"][0]["success"] is False
    assert "不支持" in body["resultData"][0]["idMessage"]


def test_chlor_two_class_model_accepts_fire(client, monkeypatch):
    _names(monkeypatch, {"chlor": {0: "fire", 1: "smoke"}})
    body = client.post("/AI/video/security/addUrl", json=[{
        "id": "c2", "streamUrl": "", "image": "/tmp/a.jpg", "algorithmCode": 5,
        "objectClassId": [1, 2], "callBackUrl": "http://cb"}]).get_json()
    assert body["resultData"][0]["success"] is True
    assert client.manager.added[-1].scenario_ids == [1, 2]


def test_chlor_empty_object_class_auto_restricts(client, monkeypatch):
    _names(monkeypatch, {"chlor": {0: "fire", 1: "smoke"}})
    body = client.post("/AI/video/security/addUrl", json=[{
        "id": "c3", "streamUrl": "", "image": "/tmp/a.jpg", "algorithmCode": 5,
        "callBackUrl": "http://cb"}]).get_json()
    assert body["resultData"][0]["success"] is True
    assert client.manager.added[-1].scenario_ids == [1, 2]


def test_water_model_missing_steam_rejects(client, monkeypatch):
    _names(monkeypatch, {"water": {0: "water"}})
    body = client.post("/AI/video/security/addUrl", json=[{
        "id": "w1", "streamUrl": "", "image": "/tmp/a.jpg", "algorithmCode": 6,
        "objectClassId": [1], "callBackUrl": "http://cb"}]).get_json()
    assert body["resultData"][0]["success"] is False


def test_behavior_model_missing_sleeping(client, monkeypatch):
    _names(monkeypatch, {"behavior": {0: "person", 1: "head", 2: "helmet", 9: "phone"}})
    # objectClassId 4 = 睡岗，模型没有 sleeping 类
    body = client.post("/AI/video/security/addUrl", json=[{
        "id": "b1", "streamUrl": "", "image": "/tmp/a.jpg", "algorithmCode": 0,
        "objectClassId": [4], "callBackUrl": "http://cb"}]).get_json()
    assert body["resultData"][0]["success"] is False


def test_behavior_model_available_scenarios_pass(client, monkeypatch):
    _names(monkeypatch, {"behavior": {0: "person", 1: "head", 2: "helmet", 9: "phone"}})
    body = client.post("/AI/video/security/addUrl", json=[{
        "id": "b2", "streamUrl": "", "image": "/tmp/a.jpg", "algorithmCode": 0,
        "objectClassId": [0, 2, 9], "callBackUrl": "http://cb"}]).get_json()
    assert body["resultData"][0]["success"] is True


def test_names_unavailable_skips_validation(client, monkeypatch):
    _names(monkeypatch, {"chlor": {}})
    body = client.post("/AI/video/security/addUrl", json=[{
        "id": "c4", "streamUrl": "", "image": "/tmp/a.jpg", "algorithmCode": 5,
        "objectClassId": [0], "callBackUrl": "http://cb"}]).get_json()
    assert body["resultData"][0]["success"] is True

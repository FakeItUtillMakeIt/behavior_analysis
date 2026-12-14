from __future__ import annotations

import pytest
from flask import Flask

import security_api


class FakeManager:
    def __init__(self):
        self.added = []
        self.stopped = []

    def add(self, spec):
        if spec.task_id == "dup":
            return False, "id已存在"
        self.added.append(spec)
        return True, "任务已启动"

    def stop(self, task_id, timeout=5.0):
        if task_id == "missing":
            return False, "未找到任务: missing"
        self.stopped.append(task_id)
        return True, "已停止"

    def query(self):
        return [{"id": "t1", "state": 1, "msg": "正在运行"}]


class FakeConfig:
    def __init__(self):
        self.data = {"alarm_tiem_interval": 5, "pipeConcurrency": 16}

    def snapshot(self):
        return dict(self.data)

    def update(self, patch):
        if "bad" in patch:
            return False, "未知配置项: bad"
        self.data.update(patch)
        return True, "ok"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(security_api, "_manager", FakeManager())
    monkeypatch.setattr(security_api, "_config", FakeConfig())
    app = Flask(__name__)
    app.register_blueprint(security_api.security_bp)
    return app.test_client()


def test_add_url_success(client):
    r = client.post("/AI/video/security/addUrl", json=[{
        "id": "t1", "streamUrl": "rtsp://x", "algorithmCode": 0,
        "polPoints": [], "objectClassId": [0], "callBackUrl": "http://cb",
    }])
    body = r.get_json()
    assert r.status_code == 200
    assert body["statusCode"] == 1
    assert body["resultData"][0] == {"id": "t1", "idMessage": "任务已启动", "success": True}


def test_add_url_rejects_non_list(client):
    body = client.post("/AI/video/security/addUrl", json={"id": "x"}).get_json()
    assert body["statusCode"] == 0


def test_add_url_partial_failure(client):
    body = client.post("/AI/video/security/addUrl", json=[
        {"id": "t1", "streamUrl": "rtsp://x", "algorithmCode": 0},
        {"id": "dup", "streamUrl": "rtsp://y", "algorithmCode": 0},
    ]).get_json()
    assert body["statusCode"] == 1
    assert body["resultData"][1]["success"] is False
    assert body["resultData"][1]["idMessage"] == "id已存在"


def test_add_url_unsupported_algorithm(client):
    body = client.post("/AI/video/security/addUrl", json=[
        {"id": "r1", "streamUrl": "rtsp://x", "algorithmCode": 7},
    ]).get_json()
    assert body["resultData"][0]["success"] is False
    assert "不支持" in body["resultData"][0]["idMessage"]


def test_stop_url(client):
    body = client.post("/AI/video/security/stopUrl", json=[{"id": "t1"}]).get_json()
    assert body["statusCode"] == 1 and body["resultData"][0]["success"] is True
    body = client.post("/AI/video/security/stopUrl", json=[{"id": "missing"}]).get_json()
    assert body["resultData"][0]["success"] is False


def test_heart(client):
    for method in (client.get, client.post):
        body = method("/AI/video/security/heart").get_json()
        assert body["statusCode"] == 1 and body["message"] == "请求成功"


def test_query_url(client):
    body = client.get("/AI/video/security/queryUrl").get_json()
    assert body["statusCode"] == 1
    assert body["resultData"][0]["id"] == "t1"


def test_query_config(client):
    body = client.get("/AI/video/security/queryConfig").get_json()
    assert body["statusCode"] == 1
    assert body["resultData"]["alarm_tiem_interval"] == 5


def test_modify_config(client):
    assert client.post("/AI/video/security/modifyConfig", json={"alarm_tiem_interval": 9}).get_json()["statusCode"] == 1
    assert client.post("/AI/video/security/modifyConfig", json={"bad": 1}).get_json()["statusCode"] == 0


def test_add_url_unknown_object_class(client):
    body = client.post("/AI/video/security/addUrl", json=[
        {"id": "o1", "streamUrl": "rtsp://x", "algorithmCode": 0, "objectClassId": [0, 77]},
        {"id": "o2", "streamUrl": "rtsp://y", "algorithmCode": 0, "objectClassId": [0]},
    ]).get_json()
    assert body["resultData"][0]["success"] is False
    assert "77" in body["resultData"][0]["idMessage"]
    assert body["resultData"][1]["success"] is True


def test_build_callback_payload_fields():
    spec = type("S", (), {"task_id": "t1", "common_param": None, "callback_url": "http://cb"})()
    alarm = {"alarm_counts": {0: 1}, "ori_img": "AAA", "alarm_img": "BBB"}
    payload = security_api.build_callback_payload(spec, alarm, "behavior")
    assert payload["commonParam"] == {}
    assert payload["id"] == "t1"
    assert payload["oriImg"] == "AAA"
    assert payload["resultImg"] == "BBB"
    assert payload["statusCode"] == 103
    assert isinstance(payload["timestamp"], int)


def test_build_callback_payload_fight_not_pushed():
    spec = type("S", (), {"task_id": "t1", "common_param": {}, "callback_url": "http://cb"})()
    assert security_api.build_callback_payload(spec, {"alarm_counts": {11: 1}}, "behavior") is None


def _jpg_b64(w, h):
    import base64
    import cv2
    import numpy as np
    ok, buf = cv2.imencode(".jpg", np.zeros((h, w, 3), dtype=np.uint8))
    return base64.b64encode(buf).decode()


def test_resize_image_b64():
    import base64
    import cv2
    import numpy as np
    out = security_api.resize_image_b64(_jpg_b64(32, 24), 16, 12)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(out), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (12, 16)


def test_apply_debug_mode(monkeypatch):
    import logger
    monkeypatch.setattr(logger.inner_logger, "setLevel", lambda lvl: setattr(logger.inner_logger, "level", lvl))
    security_api.apply_debug_mode({"is_debug_mode": True})
    assert logger.inner_logger.level == logger.logging.DEBUG

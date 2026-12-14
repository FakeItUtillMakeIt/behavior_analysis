from __future__ import annotations

import json

from security_config import SecurityConfig


def test_defaults_when_file_missing(tmp_path):
    cfg = SecurityConfig(str(tmp_path / "none.json"))
    assert cfg.get("pipeConcurrency") == 16
    assert cfg.get("alarm_tiem_interval") == 5


def test_update_persists(tmp_path):
    p = tmp_path / "cfg.json"
    cfg = SecurityConfig(str(p))
    ok, msg = cfg.update({"alarm_tiem_interval": 10})
    assert ok, msg
    assert cfg.get("alarm_tiem_interval") == 10
    assert json.loads(p.read_text())["alarm_tiem_interval"] == 10


def test_update_rejects_unknown_key(tmp_path):
    cfg = SecurityConfig(str(tmp_path / "cfg.json"))
    ok, msg = cfg.update({"nope": 1})
    assert not ok and "nope" in msg
    assert "nope" not in cfg.snapshot()


def test_update_rejects_bad_value(tmp_path):
    cfg = SecurityConfig(str(tmp_path / "cfg.json"))
    assert cfg.update({"alarm_tiem_interval": -1})[0] is False
    assert cfg.update({"is_debug_mode": "yes"})[0] is False
    assert cfg.update({"threshold_alarm_rate": 2.0})[0] is False


def test_load_ignores_invalid_values(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text('{"pipeConcurrency": null, "alarm_tiem_interval": -3, "is_debug_mode": "yes"}')
    cfg = SecurityConfig(str(p))
    assert cfg.get("pipeConcurrency") == 16
    assert cfg.get("alarm_tiem_interval") == 5
    assert cfg.get("is_debug_mode") is False

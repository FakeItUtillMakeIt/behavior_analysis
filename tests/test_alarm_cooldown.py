from __future__ import annotations

from detect_behavior import alarm_cooldown_elapsed, alarm_poll_interval


def test_elapsed_respects_large_cooldown():
    assert alarm_cooldown_elapsed(100, 90, 10) is True
    assert alarm_cooldown_elapsed(100, 91, 10) is False
    # >5 秒的冷却必须完整生效（旧实现被 min(5, cooldown) 截断）
    assert alarm_cooldown_elapsed(100, 45, 60) is False
    assert alarm_cooldown_elapsed(100, 39, 60) is True
    assert alarm_cooldown_elapsed(100, 95, 10) is False


def test_elapsed_zero_or_negative_means_no_cooldown():
    assert alarm_cooldown_elapsed(100, 100, 0) is True
    assert alarm_cooldown_elapsed(100, 99.999, 0) is True
    assert alarm_cooldown_elapsed(100, 100, -1) is True


def test_poll_interval():
    assert alarm_poll_interval(0) == 1.0
    assert alarm_poll_interval(-1) == 1.0
    assert alarm_poll_interval(10) == 1.0
    assert alarm_poll_interval(0.3) == 0.3
    assert alarm_poll_interval(60) == 1.0


def test_security_config_accepts_large_and_zero(tmp_path):
    from security_config import SecurityConfig
    cfg = SecurityConfig(str(tmp_path / "c.json"))
    assert cfg.update({"alarm_tiem_interval": 60})[0] is True
    assert cfg.get("alarm_tiem_interval") == 60
    assert cfg.update({"alarm_tiem_interval": 0})[0] is True

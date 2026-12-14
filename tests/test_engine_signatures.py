from __future__ import annotations

import inspect

import detect_behavior
import detect_chlor

NEW_PARAMS = {"skip_frame", "alarm_cooldown"}


def test_combined_stream_accepts_overrides():
    sig = inspect.signature(detect_behavior.detect_video_combined_stream)
    for name in NEW_PARAMS | {"window_size", "alarm_rate_thr"}:
        assert name in sig.parameters
        assert sig.parameters[name].default is None


def test_chlor_stream_accepts_overrides():
    sig = inspect.signature(detect_chlor.detect_video_chlor_stream)
    for name in NEW_PARAMS:
        assert name in sig.parameters
        assert sig.parameters[name].default is None


def test_videomae_stream_accepts_cooldown():
    sig = inspect.signature(detect_behavior.detect_videomae_stream)
    assert "alarm_cooldown" in sig.parameters
    assert sig.parameters["alarm_cooldown"].default is None

from __future__ import annotations

import numpy as np

import scenarios_behavior
import scenarios_chlor
import scenarios_water


def test_behavior_filter_by_class_threshold():
    scenarios_behavior.load_scenario_config({"class_thresholds": {"phone": 0.9}})
    dets = [[0, 0, 10, 10, 0.8, 9], [0, 0, 10, 10, 0.95, 9], [0, 0, 10, 10, 0.1, 0]]
    kept = scenarios_behavior.filter_by_class_thresholds(dets)
    assert len(kept) == 2  # person 无阈值保留，phone 仅 0.95 保留
    assert all(d[4] >= 0.9 for d in kept if int(d[5]) == 9)


def test_behavior_no_threshold_keeps_all():
    scenarios_behavior.load_scenario_config({"class_thresholds": {}})
    dets = [[0, 0, 10, 10, 0.1, 9]]
    assert scenarios_behavior.filter_by_class_thresholds(dets) == dets


def test_water_class_threshold_override():
    scenarios_water.load_scenario_config({"class_thresholds": {"smoke": 0.9}})
    dets = [[0, 0, 10, 10, 0.86, 1]]
    assert scenarios_water.run_water_scenario_checks(dets, [1]) == {1: 0}
    scenarios_water.load_scenario_config({"class_thresholds": {"smoke": 0.5}})
    assert scenarios_water.run_water_scenario_checks(dets, [1]) == {1: 1}


def test_chlor_class_threshold_override():
    scenarios_chlor.load_scenario_config({"class_thresholds": {"fire": 0.95}})
    dets = [[0, 0, 10, 10, 0.9, 1]]
    assert scenarios_chlor.run_chlor_scenario_checks(dets, [1]) == {1: 0}
    scenarios_chlor.load_scenario_config({"class_thresholds": {"fire": 0.5}})
    assert scenarios_chlor.run_chlor_scenario_checks(dets, [1]) == {1: 1}


def test_water_legacy_keys_still_work():
    scenarios_water.load_scenario_config({"water_thresh": 0.9, "steam_thresh": 0.9})
    dets = [[0, 0, 10, 10, 0.6, 0]]
    assert scenarios_water.run_water_scenario_checks(dets, [0]) == {0: 0}


def test_image_mode_saves_annotated(monkeypatch, tmp_path):
    import detect_image

    monkeypatch.setattr(detect_image, "ALERT_IMG_DIR", str(tmp_path))
    monkeypatch.setattr(detect_image, "load_model", lambda engine, spec: object())
    monkeypatch.setattr(detect_image, "predict_frame",
                        lambda model, frame: [[10, 10, 60, 60, 0.9, 0]])

    class Spec:
        task_id = "img1"
        image = "unused"
        scenario_ids = [0]
        detect_areas = []
        algorithm_code = 0

    monkeypatch.setattr(detect_image, "decode_image",
                        lambda v: (np.zeros((120, 160, 3), dtype=np.uint8), ""))

    alarms = []
    detect_image.run_single_image(Spec(), "behavior", on_alarm=alarms.append)
    files = list(tmp_path.glob("image_alarm_*.jpg"))
    assert len(files) == 1
    assert alarms and alarms[0]["alarm_counts"]

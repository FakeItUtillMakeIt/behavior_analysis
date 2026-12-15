from __future__ import annotations

import numpy as np

import scenarios_behavior
import scenarios_chlor
import scenarios_water
import detect_image


PERSON = [[0, 0, 100, 200, 0.9, 0]]


def test_behavior_confirm_frames_basic():
    scenarios_behavior.load_scenario_config({"confirm_frames": {"0": 3}})
    state = {}
    assert scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=state)[0] == 0
    assert scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=state)[0] == 0
    assert scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=state)[0] > 0


def test_behavior_confirm_resets_on_miss():
    scenarios_behavior.load_scenario_config({"confirm_frames": {"0": 3}})
    state = {}
    scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=state)
    scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=state)
    assert scenarios_behavior.run_scenario_checks([], [0], confirm_state=state)[0] == 0
    assert scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=state)[0] == 0


def test_confirm_state_isolated_between_tasks():
    scenarios_behavior.load_scenario_config({"confirm_frames": {"0": 3}})
    s1, s2 = {}, {}
    scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=s1)
    scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=s1)
    # 第二个任务从 0 开始计数
    assert scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=s2)[0] == 0


def test_confirm_accepts_scenario_name_key():
    scenarios_behavior.load_scenario_config({"confirm_frames": {"人员入侵": 2}})
    state = {}
    assert scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=state)[0] == 0
    assert scenarios_behavior.run_scenario_checks(PERSON, [0], confirm_state=state)[0] > 0


def test_no_confirm_state_means_immediate():
    scenarios_behavior.load_scenario_config({"confirm_frames": {"0": 5}})
    assert scenarios_behavior.run_scenario_checks(PERSON, [0])[0] > 0


def test_image_mode_ignores_confirm_frames():
    scenarios_behavior.load_scenario_config({"confirm_frames": {"0": 5}})
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    out = detect_image.evaluate_frame(frame, "behavior", [0], PERSON)
    assert out["alarm_counts"] == {0: 1}


def test_chlor_confirm_frames():
    scenarios_chlor.load_scenario_config({"confirm_frames": {"fire": 2}})
    dets = [[0, 0, 50, 50, 0.9, 0]]
    class_map = scenarios_chlor.build_class_map({0: "fire"})
    state = {}
    assert scenarios_chlor.run_chlor_scenario_checks(dets, [1], class_map=class_map, confirm_state=state)[1] == 0
    assert scenarios_chlor.run_chlor_scenario_checks(dets, [1], class_map=class_map, confirm_state=state)[1] == 1
    # 图像/无 state 立即触发
    assert scenarios_chlor.run_chlor_scenario_checks(dets, [1], class_map=class_map)[1] == 1


def test_water_confirm_frames():
    scenarios_water.load_scenario_config({"confirm_frames": {"water": 2}})
    dets = [[0, 0, 50, 50, 0.9, 0]]
    state = {}
    assert scenarios_water.run_water_scenario_checks(dets, [0], confirm_state=state)[0] == 0
    assert scenarios_water.run_water_scenario_checks(dets, [0], confirm_state=state)[0] == 1

from __future__ import annotations

import numpy as np

import scenarios_chlor
import scenarios_water
import detect_image
from alarm_mapping import pick_alarm_code, ENGINE_CHLOR, ENGINE_WATER


def test_chlor_class_map_from_names():
    # 只有火焰+烟雾的新模型
    m = scenarios_chlor.build_class_map({0: "fire", 1: "smoke"})
    assert m == {0: 1, 1: 2}


def test_chlor_full_model_map():
    m = scenarios_chlor.build_class_map({0: "crystallize", 1: "fire", 2: "smoke", 3: "hose_hose"})
    assert m == {0: 0, 1: 1, 2: 2, 3: 3}


def test_chlor_two_class_model_fire_triggers_54():
    class_map = scenarios_chlor.build_class_map({0: "fire", 1: "smoke"})
    dets = [[0, 0, 50, 50, 0.9, 0]]  # 模型 class 0 = fire
    counts = scenarios_chlor.run_chlor_scenario_checks(dets, [0, 1, 2, 3], class_map=class_map)
    assert counts[1] == 1
    assert counts[0] == 0 and counts[2] == 0 and counts[3] == 0
    assert pick_alarm_code(ENGINE_CHLOR, counts) == 54


def test_chlor_two_class_model_smoke_triggers_55():
    class_map = scenarios_chlor.build_class_map({0: "fire", 1: "smoke"})
    dets = [[0, 0, 50, 50, 0.9, 1]]
    counts = scenarios_chlor.run_chlor_scenario_checks(dets, [1, 2], class_map=class_map)
    assert counts[2] == 1
    assert pick_alarm_code(ENGINE_CHLOR, counts) == 55


def test_chlor_unknown_class_ignored():
    class_map = scenarios_chlor.build_class_map({0: "fire", 1: "smoke"})
    dets = [[0, 0, 50, 50, 0.9, 5]]  # 模型里不存在的类别
    counts = scenarios_chlor.run_chlor_scenario_checks(dets, [1, 2], class_map=class_map)
    assert counts == {1: 0, 2: 0}


def test_chlor_without_map_keeps_old_behavior():
    dets = [[0, 0, 50, 50, 0.9, 1]]  # 旧语义：class 1 = 火焰
    assert scenarios_chlor.run_chlor_scenario_checks(dets, [1]) == {1: 1}


def test_water_class_map_from_names():
    assert scenarios_water.build_class_map({0: "water", 1: "smoke"}) == {0: 0, 1: 1}
    assert scenarios_water.build_class_map({0: "smoke"}) == {0: 1}


def test_water_mapped_checks():
    class_map = scenarios_water.build_class_map({0: "smoke"})
    dets = [[0, 0, 50, 50, 0.9, 0]]
    counts = scenarios_water.run_water_scenario_checks(dets, [0, 1], class_map=class_map)
    assert counts == {0: 0, 1: 1}


def test_evaluate_frame_chlor_uses_class_map():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    class_map = scenarios_chlor.build_class_map({0: "fire", 1: "smoke"})
    dets = [[10, 10, 60, 60, 0.9, 1]]  # smoke
    out = detect_image.evaluate_frame(frame, ENGINE_CHLOR, [1, 2], dets, class_map=class_map)
    assert out["alarm_counts"] == {2: 1}

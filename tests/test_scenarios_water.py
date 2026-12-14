from __future__ import annotations

import numpy as np

from scenarios_water import run_water_scenario_checks, get_water_alarm_summary
from drawing_utils import draw_water_alarm_frame


def test_water_trace_detected():
    dets = [[10, 10, 60, 60, 0.9, 0]]
    assert run_water_scenario_checks(dets, [0, 1]) == {0: 1, 1: 0}


def test_steam_below_threshold_ignored():
    dets = [[10, 10, 60, 60, 0.2, 1]]
    assert run_water_scenario_checks(dets, [1]) == {1: 0}


def test_summary_names():
    assert get_water_alarm_summary({0: 2, 1: 0}) == {"水迹": 2}


def test_draw_water_alarm_frame_shape():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = draw_water_alarm_frame(frame, [[10, 10, 60, 60, 0.9, 0]], {"水迹": 1}, {0: 1}, scenario_ids=[0, 1])
    assert out.shape == (240, 320, 3)

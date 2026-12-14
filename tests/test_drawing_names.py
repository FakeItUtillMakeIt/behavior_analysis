from __future__ import annotations

from drawing_utils import behavior_panel_items
from scenarios_behavior import ALARM_NAMES


def test_panel_items_use_current_alarm_names():
    person, safety, action = behavior_panel_items()
    # 7=聚集、8=睡岗，旧实现把 7 标成睡岗
    assert person[7] == "聚集"
    assert person[8] == "睡岗"
    assert 9 in person and person[9] == "离岗"
    for group in (person, safety, action):
        for sid, name in group.items():
            assert name == ALARM_NAMES[sid], (sid, name, ALARM_NAMES[sid])

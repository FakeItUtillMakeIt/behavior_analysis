from __future__ import annotations

from scenarios_behavior import classify_detections, person_wear_safety_belt_check
from scenarios_behavior import PERSON, SAFETY_BELT


def _det(cls, box, conf=0.9):
    return [box[0], box[1], box[2], box[3], conf, cls]


def test_person_without_belt_counts():
    dets = [
        _det(PERSON, [0, 0, 100, 200]),
        _det(PERSON, [200, 0, 300, 200]),
    ]
    boxes = classify_detections(dets, 14)
    assert person_wear_safety_belt_check(boxes) == 2


def test_person_with_belt_not_counted():
    dets = [
        _det(PERSON, [0, 0, 100, 200]),
        _det(SAFETY_BELT, [40, 80, 60, 120]),  # 中心在人框内
    ]
    boxes = classify_detections(dets, 14)
    assert person_wear_safety_belt_check(boxes) == 0


def test_belt_outside_person_still_counts_person():
    dets = [
        _det(PERSON, [0, 0, 100, 200]),
        _det(SAFETY_BELT, [500, 500, 520, 540]),  # 中心不在任何人体框内
    ]
    boxes = classify_detections(dets, 14)
    assert person_wear_safety_belt_check(boxes) == 1


def test_mixed_persons():
    dets = [
        _det(PERSON, [0, 0, 100, 200]),      # 有带
        _det(SAFETY_BELT, [40, 80, 60, 120]),
        _det(PERSON, [300, 0, 400, 200]),    # 无带
    ]
    boxes = classify_detections(dets, 14)
    assert person_wear_safety_belt_check(boxes) == 1


def test_no_person_returns_zero():
    dets = [_det(SAFETY_BELT, [40, 80, 60, 120])]
    boxes = classify_detections(dets, 14)
    assert person_wear_safety_belt_check(boxes) == 0

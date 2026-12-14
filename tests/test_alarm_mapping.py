from __future__ import annotations

from alarm_mapping import (
    ALGORITHM_BEHAVIOR, ALGORITHM_CHLOR, ALGORITHM_WATER, ALGORITHM_RELATION,
    ENGINE_BEHAVIOR, ENGINE_CHLOR, ENGINE_WATER,
    algorithm_to_engine, translate_object_class_ids, normalize_pol_points,
    split_behavior_ids, pick_alarm_code,
)


def test_algorithm_to_engine():
    assert algorithm_to_engine(0) == ENGINE_BEHAVIOR
    assert algorithm_to_engine(5) == ENGINE_CHLOR
    assert algorithm_to_engine(6) == ENGINE_WATER
    assert algorithm_to_engine(7) is None
    assert algorithm_to_engine(99) is None


def test_translate_behavior_object_class_ids():
    ids, invalid = translate_object_class_ids(ALGORITHM_BEHAVIOR, [0, 1, 2, 3, 6])
    assert ids == [0, 7, 1, 2, 10]
    assert invalid == []


def test_translate_unknown_object_class_id():
    ids, invalid = translate_object_class_ids(ALGORITHM_BEHAVIOR, [0, 77])
    assert ids == [0]
    assert invalid == [77]


def test_translate_empty_means_all():
    ids, invalid = translate_object_class_ids(ALGORITHM_CHLOR, [])
    assert ids == [0, 1, 2, 3]
    assert invalid == []


def test_normalize_pol_points_forms():
    assert normalize_pol_points(None) == []
    assert normalize_pol_points([]) == []
    assert normalize_pol_points([[]]) == []
    assert normalize_pol_points([0, 0, 10, 0, 10, 10, 0, 10]) == [[0, 0, 10, 0, 10, 10, 0, 10]]
    assert normalize_pol_points([[0, 0, 10, 0, 10, 10, 0, 10]]) == [[0, 0, 10, 0, 10, 10, 0, 10]]
    assert normalize_pol_points([[[0, 0], [10, 0], [10, 10], [0, 10]]]) == [[0, 0, 10, 0, 10, 10, 0, 10]]
    assert normalize_pol_points([[1, 2, 3]]) == []


def test_split_behavior_ids():
    assert split_behavior_ids([0, 7, 10]) == ([0, 7], [10])
    assert split_behavior_ids([11]) == ([], [11])


def test_pick_alarm_code_priority():
    assert pick_alarm_code(ENGINE_BEHAVIOR, {8: 1, 0: 1}) == 103
    assert pick_alarm_code(ENGINE_BEHAVIOR, {9: 1}) == 104
    assert pick_alarm_code(ENGINE_BEHAVIOR, {11: 1}) is None
    assert pick_alarm_code(ENGINE_BEHAVIOR, {}) is None
    assert pick_alarm_code(ENGINE_CHLOR, {2: 1}) == 55
    assert pick_alarm_code(ENGINE_WATER, {1: 2}) == 181

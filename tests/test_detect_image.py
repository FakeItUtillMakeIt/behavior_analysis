from __future__ import annotations

import base64
import os

import cv2
import numpy as np

import detect_image
from alarm_mapping import ENGINE_BEHAVIOR, ENGINE_CHLOR, ENGINE_WATER, image_unsupported_ids


def _jpg_bytes(w=64, h=48):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), 100, dtype=np.uint8))
    return buf.tobytes()


def test_decode_image_from_path(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(_jpg_bytes())
    frame, err = detect_image.decode_image(str(p))
    assert frame is not None and err == ""
    assert frame.shape[:2] == (48, 64)


def test_decode_image_from_bare_base64():
    b64 = base64.b64encode(_jpg_bytes()).decode()
    frame, err = detect_image.decode_image(b64)
    assert frame is not None and err == ""
    assert frame.shape[:2] == (48, 64)


def test_decode_image_rejects_missing_path():
    frame, err = detect_image.decode_image("/tmp/definitely_missing_9527.jpg")
    assert frame is None and "不存在" in err


def test_decode_image_rejects_garbage():
    frame, err = detect_image.decode_image("not-a-path-nor-base64")
    assert frame is None and err


def test_decode_image_rejects_oversized():
    big = base64.b64encode(b"\xff" * (detect_image.MAX_IMAGE_BYTES + 10)).decode()
    frame, err = detect_image.decode_image(big)
    assert frame is None and "10MB" in err


def test_image_unsupported_ids_behavior():
    ids, bad = image_unsupported_ids(0, [0, 7, 1, 8, 9, 10, 11])
    assert ids == [0, 7, 1]
    assert bad == [8, 9, 10, 11]


def test_image_unsupported_ids_chlor_water():
    assert image_unsupported_ids(5, [0, 1, 2, 3]) == ([0, 1, 2, 3], [])
    assert image_unsupported_ids(6, [0, 1]) == ([0, 1], [])


def _frame():
    return np.zeros((240, 320, 3), dtype=np.uint8)


def test_evaluate_frame_behavior_alarm():
    dets = [[10, 10, 60, 200, 0.9, 0]]  # 人 -> 入侵
    out = detect_image.evaluate_frame(_frame(), ENGINE_BEHAVIOR, [0], dets)
    assert out["alarm_counts"][0] == 1
    assert out["annotated"].shape == (240, 320, 3)


def test_evaluate_frame_no_alarm():
    out = detect_image.evaluate_frame(_frame(), ENGINE_BEHAVIOR, [0], [])
    assert out["alarm_counts"] == {}
    assert out["annotated"] is not None


def test_evaluate_frame_chlor():
    dets = [[10, 10, 60, 60, 0.9, 1]]  # 火焰
    out = detect_image.evaluate_frame(_frame(), ENGINE_CHLOR, [1], dets)
    assert out["alarm_counts"][1] == 1


def test_evaluate_frame_water():
    dets = [[10, 10, 60, 60, 0.9, 0]]  # 水迹
    out = detect_image.evaluate_frame(_frame(), ENGINE_WATER, [0, 1], dets)
    assert out["alarm_counts"][0] == 1


def test_detect_area_filtering_applies():
    dets = [[10, 10, 60, 60, 0.9, 0]]
    # 检测框中心 (35,35) 不在右侧区域，应被过滤掉
    out = detect_image.evaluate_frame(_frame(), ENGINE_BEHAVIOR, [0], dets,
                                      detect_areas=[[200, 0, 320, 0, 320, 240, 200, 240]])
    assert out["alarm_counts"] == {}

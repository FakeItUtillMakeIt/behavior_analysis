"""
单图检测

用于 adapt.md 的 addUrl 扩展字段 image（本地路径或裸 base64）：
一次性推理 → 判定 → 画图 → 回调，任务随即结束。
"""
from __future__ import annotations

import base64
import binascii
import os
import time

import cv2
import numpy as np

from alarm_mapping import ENGINE_BEHAVIOR, ENGINE_CHLOR, ENGINE_WATER, pick_alarm_code
from logger import inner_logger

# 图片大小上限（解码前字符串约 4/3 倍，按解码后字节判断）
MAX_IMAGE_BYTES = 10 * 1024 * 1024

_LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resource", "logo.png")

# 单图告警标注图落盘目录
ALERT_IMG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "alert_images")


def _logo():
    return _LOGO_PATH if os.path.exists(_LOGO_PATH) else None


def decode_image(image_value):
    """
    解析 image 字段

    Args:
        image_value: 本地图片路径，或不带 data: 前缀的裸 base64

    Returns:
        (frame_bgr | None, 错误信息)
    """
    if not image_value or not isinstance(image_value, str):
        return None, "缺少 image"

    value = image_value.strip()

    # 1) 本地路径
    if os.path.exists(value):
        frame = cv2.imread(value, cv2.IMREAD_COLOR)
        if frame is None:
            return None, f"图片读取失败: {value}"
        return frame, ""

    # 2) base64（容错：若上游带了 data: 前缀，剥掉）
    payload = value
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    # 形如路径但文件不存在，给出明确原因（base64 不含扩展名）
    if payload.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        return None, f"图片文件不存在: {value}"

    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None, "image 既不是存在的文件路径，也不是合法 base64"

    if len(raw) > MAX_IMAGE_BYTES:
        return None, "图片超过 10MB 限制"

    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None, "base64 内容无法解码为图片"
    return frame, ""


def _filter_by_areas(dets, detect_areas):
    """按 polPoints 归一化后的区域过滤（中心点判定）"""
    if not detect_areas:
        return dets
    from scenarios_behavior import check_det_in_area
    kept, _ = check_det_in_area(dets, detect_areas)
    return kept


def predict_frame(model, frame):
    """单帧推理，返回 [[x1,y1,x2,y2,conf,cls], ...]"""
    results = model.predict(frame, device="0" if _cuda_available() else "cpu", verbose=False)
    dets = []
    if not results:
        return dets
    boxes = getattr(results[0], "boxes", None)
    if boxes is None:
        return dets

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy()
    for i in range(len(xyxy)):
        dets.append([
            float(xyxy[i][0]), float(xyxy[i][1]),
            float(xyxy[i][2]), float(xyxy[i][3]),
            float(confs[i]), int(classes[i]),
        ])
    return dets


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def evaluate_frame(frame, engine, scenario_ids, all_dets, detect_areas=None, class_map=None):
    """
    单帧判定 + 画图

    Args:
        class_map: {模型类别ID: 场景ID}；氯碱/水迹水汽模型用类别名映射后传入

    Returns:
        dict: {"alarm_counts": {场景ID: 计数>0}, "scenarios": {名称: 计数}, "annotated": ndarray}
    """
    if detect_areas:
        all_dets = _filter_by_areas(all_dets, detect_areas)

    if engine == ENGINE_CHLOR:
        from scenarios_chlor import run_chlor_scenario_checks, get_chlor_alarm_summary
        from drawing_utils import draw_chlor_alarm_frame
        raw_counts = run_chlor_scenario_checks(all_dets, scenario_ids, class_map=class_map)
        names = get_chlor_alarm_summary(raw_counts)
        counts = {sid: c for sid, c in raw_counts.items() if c > 0}
        annotated = draw_chlor_alarm_frame(
            frame, all_dets, names, counts, logo_path=_logo(), scenario_ids=scenario_ids
        )
    elif engine == ENGINE_WATER:
        from scenarios_water import run_water_scenario_checks, get_water_alarm_summary
        from drawing_utils import draw_water_alarm_frame
        raw_counts = run_water_scenario_checks(all_dets, scenario_ids, class_map=class_map)
        names = get_water_alarm_summary(raw_counts)
        counts = {sid: c for sid, c in raw_counts.items() if c > 0}
        annotated = draw_water_alarm_frame(
            frame, all_dets, names, counts, logo_path=_logo(), scenario_ids=scenario_ids
        )
    elif engine == ENGINE_BEHAVIOR:
        from scenarios_behavior import run_scenario_checks, get_alarm_summary
        from drawing_utils import draw_alarm_frame
        raw_counts = run_scenario_checks(all_dets, scenario_ids)
        names = get_alarm_summary(raw_counts)
        counts = {sid: c for sid, c in raw_counts.items() if c > 0}
        annotated = draw_alarm_frame(
            frame, all_dets, all_dets, names, counts,
            logo_path=_logo(), scenario_ids=scenario_ids
        )
    else:
        raise ValueError(f"不支持的引擎: {engine}")

    return {"alarm_counts": counts, "scenarios": names, "annotated": annotated}


def build_engine_class_map(engine, model):
    """按引擎从模型类别名生成映射（行为模型不需要，返回 None）"""
    names = getattr(model, "names", None) or {}
    if engine == ENGINE_CHLOR:
        from scenarios_chlor import build_class_map
        return build_class_map(names)
    if engine == ENGINE_WATER:
        from scenarios_water import build_class_map
        return build_class_map(names)
    return None


def load_model(engine, spec):
    """按引擎加载模型（测试可替换本函数）"""
    from ultralytics import YOLO
    import detect_behavior
    import detect_chlor
    import detect_water

    if engine == ENGINE_BEHAVIOR:
        path = detect_behavior.load_config().get("yolo_model")
    elif engine == ENGINE_CHLOR:
        path = detect_chlor.load_config().get("chlor_model")
    elif engine == ENGINE_WATER:
        path = detect_water.load_config().get("water_model")
    else:
        raise ValueError(f"不支持的引擎: {engine}")
    return YOLO(path)


def run_single_image(spec, engine, on_alarm=None, on_frame=None):
    """
    单图任务主流程：解码 → 推理 → 判定 → 命中则回调

    Returns:
        dict: evaluate_frame 的结果；失败返回 None
    """
    frame, err = decode_image(spec.image)
    if frame is None:
        inner_logger.error(f"单图任务 {spec.task_id} 解码失败: {err}")
        return None

    if on_frame is not None:
        on_frame()

    model = load_model(engine, spec)
    dets = predict_frame(model, frame)

    class_map = build_engine_class_map(engine, model)
    result = evaluate_frame(frame, engine, spec.scenario_ids, dets, spec.detect_areas, class_map=class_map)

    if result["alarm_counts"]:
        # 落盘标注图，与流式引擎行为一致
        try:
            os.makedirs(ALERT_IMG_DIR, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            code_list = []
            for sid in sorted(result["alarm_counts"]):
                code = pick_alarm_code(engine, {sid: 1})
                if code:
                    code_list.append(str(code))
            codes = "+".join(code_list) if code_list else "alarm"
            img_path = os.path.join(ALERT_IMG_DIR, f"image_alarm_{stamp}_{spec.task_id}_status{codes}.jpg")
            cv2.imwrite(img_path, result["annotated"])
            inner_logger.info(f"单图告警图片已保存: {img_path}")
        except Exception as e:
            inner_logger.error(f"单图告警图片保存失败: {e}")

    if result["alarm_counts"] and on_alarm is not None:
        _, ori_buf = cv2.imencode(".jpg", frame)
        _, res_buf = cv2.imencode(".jpg", result["annotated"])
        on_alarm({
            "type": f"{engine}_image_alarm",
            "has_alarm": True,
            "alarm_counts": result["alarm_counts"],
            "scenarios": result["scenarios"],
            "ori_img": base64.b64encode(ori_buf).decode("utf-8") if ori_buf is not None else "",
            "alarm_img": base64.b64encode(res_buf).decode("utf-8") if res_buf is not None else "",
            "frame": 0,
        })

    inner_logger.info(f"单图任务 {spec.task_id} 完成: alarms={result['scenarios']}")
    return result


def preflight_image(image_value):
    """
    图片任务预检：可解码 + 大小合规

    Returns:
        (是否通过, 中文原因)
    """
    frame, err = decode_image(image_value)
    if frame is None:
        return False, err
    return True, ""

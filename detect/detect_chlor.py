#氯碱场景检测

from ultralytics import YOLO
import json,numpy as np
import base64
import cv2
import os
import torch
import threading,time
from PIL import Image
from logger import inner_logger
from drawing_utils import draw_chlor_alarm_frame
from scenarios_chlor import load_scenario_config, run_chlor_scenario_checks, get_chlor_alarm_summary, YOLO_SCENARIO_CHLOR_IDS, CHLOR_ALARM_NAMES, build_class_map


_chlor_config=None

def load_config():
    """加载氯碱配置文件"""
    global _chlor_config
    if _chlor_config is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(project_root, 'config', 'chlor_config.json')
        try:
            with open(config_path, 'r') as f:
                _chlor_config = json.load(f)
            inner_logger.info(f"加载配置文件: {config_path}")
        except Exception as e:
            inner_logger.error(f"加载配置文件失败: {e}")
            _chlor_config = {
                "yolo_model": "./models/yolo/chlor_20260317.pt"
            }
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for key in ['chlor_model']:
        if key in _chlor_config and not os.path.isabs(_chlor_config[key]):
            _chlor_config[key] = os.path.join(project_root, _chlor_config[key].lstrip('./'))
    
    load_scenario_config(_chlor_config)
    
    return _chlor_config


def is_rtsp_url(url):
    return url.lower().startswith('rtsp://')


def point_in_poly(point, poly):
    x, y = point
    if poly and len(poly) == 1 and isinstance(poly[0], list):
        poly = poly[0]
    vertices = []
    if poly and isinstance(poly[0], (int, float)):
        for i in range(0, len(poly), 2):
            if i + 1 < len(poly):
                vertices.append((float(poly[i]), float(poly[i+1])))
    elif poly and isinstance(poly[0], (list, tuple)):
        for p in poly:
            if len(p) >= 2:
                vertices.append((float(p[0]), float(p[1])))
    else:
        return False
    if len(vertices) < 3:
        return False
    inside = False
    n = len(vertices)
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) < 1e-10 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        if ((y1 > y) != (y2 > y)):
            x_intersect = x1 + (x2 - x1) * (y - y1) / (y2 - y1)
            if x_intersect > x:
                inside = not inside
    return inside


def check_det_in_area(dets, area):
    if len(area) == 0:
        return dets, "全域检测"
    for each_area in area:
        if len(each_area) != 8:
            inner_logger.error(f"area format error: {each_area}")
            return dets, "检测区域格式错误"
    dets_in_area = []
    for det in dets:
        det_center = [(det[0] + det[2]) / 2, (det[1] + det[3]) / 2]
        for each_area in area:
            if point_in_poly(det_center, each_area):
                dets_in_area.append(det)
    return dets_in_area, ""


def detect_video_chlor_stream(video_path, chlor_model_path, scenario_ids, callback=None, detect_areas=None, stop_event=None, skip_frame=None, alarm_cooldown=None, frame_hook=None):
    """
    氯碱场景流式检测

    Args:
        video_path: 视频路径或RTSP流地址
        chlor_model_path: 氯碱YOLO模型路径
        scenario_ids: 场景检测ID列表 [0,1,2,3]
        callback: 回调函数 callback(frame_info)
        detect_areas: 检测区域
        stop_event: 停止事件
        skip_frame: 推理跳帧，None 时默认 3
        alarm_cooldown: 告警冷却秒数，None 时默认 5.0
        frame_hook: 每读取一帧调用一次的无参回调（用于 fps 统计）

    Returns:
        dict: 最终检测结果
    """
    skip_frame = 3 if skip_frame is None else max(1, int(skip_frame))
    alarm_cooldown = 5.0 if alarm_cooldown is None else float(alarm_cooldown)

    chlor_model = YOLO(chlor_model_path)
    # 按模型自带类别名建立映射，兼容类别裁减/顺序变化
    class_map = build_class_map(chlor_model.names)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        inner_logger.error(f"无法打开视频: {video_path}")
        return None

    video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    is_rtsp = is_rtsp_url(video_path)

    frame_number = 0
    # 每任务独立的连续确认帧状态
    confirm_state = {}

    total_detections = []
    all_frame_alarms = []
    all_alarm_scenarios = {}

    has_alarm = False
    last_alarm_time = 0
    last_annotated_img = None

    alert_img_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'alert_images')
    os.makedirs(alert_img_dir, exist_ok=True)

    inner_logger.info(f"开始氯碱场景流式检测: is_rtsp={is_rtsp}, frames={video_frame_count}, scenarios={scenario_ids}")

    while cap.isOpened():
        if stop_event is not None and stop_event.is_set():
            inner_logger.info("氯碱流式检测收到停止信号，退出")
            break

        ret, frame = cap.read()
        if not ret:
            if is_rtsp:
                inner_logger.warning("RTSP流断开，尝试重连...")
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(video_path)
                continue
            else:
                break

        if frame_hook is not None:
            frame_hook()

        if frame_number % skip_frame == 0:
            results = chlor_model.predict(frame, device="0" if torch.cuda.is_available() else "cpu", verbose=False)

            all_dets = []
            if results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy()

                for i in range(len(boxes)):
                    all_dets.append([
                        float(boxes[i][0]), float(boxes[i][1]),
                        float(boxes[i][2]), float(boxes[i][3]),
                        float(confs[i]), int(classes[i])
                    ])

            if detect_areas:
                all_dets, _ = check_det_in_area(all_dets, detect_areas)

            for det in all_dets:
                x1, y1, x2, y2, conf, cls = det
                total_detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'class_id': cls,
                    'class_name': chlor_model.names[int(cls)] if int(cls) < len(chlor_model.names) else str(cls),
                })

            scenario_results = run_chlor_scenario_checks(all_dets, scenario_ids, class_map=class_map, confirm_state=confirm_state)
            alarm_summary = get_chlor_alarm_summary(scenario_results)
            frame_scenarios = alarm_summary
            frame_has_alarm = bool(alarm_summary)

            frame_info = {
                'frame': frame_number,
                'timestamp': time.time(),
                'has_alarm': frame_has_alarm,
                'scenarios': frame_scenarios,
                'detection_count': len(all_dets),
                'frame_obj': frame.copy() if frame_has_alarm else None,
                'detections': all_dets.copy() if frame_has_alarm else [],
                'alarm_counts': scenario_results if frame_has_alarm else {}
            }
            all_frame_alarms.append(frame_info)

            if frame_has_alarm:
                for name, count in frame_scenarios.items():
                    all_alarm_scenarios[name] = all_alarm_scenarios.get(name, 0) + count
                has_alarm = True

            if frame_has_alarm and callback:
                current_time = time.time()
                if current_time - last_alarm_time >= alarm_cooldown:
                    last_alarm_time = current_time

                    # 原始帧（绘制前）编码，供回调 oriImg 使用
                    _, ori_buffer = cv2.imencode('.jpg', frame)
                    ori_b64 = base64.b64encode(ori_buffer).decode('utf-8')

                    logo_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'resource', 'logo.png')
                    if not os.path.exists(logo_path):
                        logo_path = None
                    alarm_img = draw_chlor_alarm_frame(
                        frame, all_dets, frame_scenarios, scenario_results,
                        logo_path=logo_path, scenario_ids=scenario_ids
                    )
                    _, buffer = cv2.imencode('.jpg', alarm_img)
                    img_base64 = base64.b64encode(buffer).decode('utf-8')
                    last_annotated_img = alarm_img

                    timestamp_str = time.strftime('%Y%m%d_%H%M%S')
                    alarm_desc = "+".join([f"{k}({v})" for k, v in frame_scenarios.items()]) if frame_scenarios else "unknown"
                    img_filename = f"chlor_alarm_{timestamp_str}_f{frame_number}_{alarm_desc}.jpg"
                    img_path = os.path.join(alert_img_dir, img_filename)
                    cv2.imwrite(img_path, alarm_img)
                    inner_logger.info(f"氯碱告警图片已保存: {img_path}")

                    callback({
                        'type': 'chlor_alarm',
                        'has_alarm': True,
                        'frame': frame_number,
                        'scenarios': frame_scenarios,
                        'detection_count': len(all_dets),
                        'alarm_counts': scenario_results,
                        'image_base64': img_base64,
                        'ori_img': ori_b64,
                        'frame_obj': alarm_img,
                        'detections': all_dets,
                        'timestamp': time.time()
                    })

        frame_number += 1

    cap.release()
    inner_logger.info(f"氯碱场景流式检测完成: has_alarm={has_alarm}")

    annotated_base64 = None
    if last_annotated_img is not None:
        _, buffer = cv2.imencode('.jpg', last_annotated_img)
        annotated_base64 = base64.b64encode(buffer).decode('utf-8')

    return {
        'has_alarm': has_alarm,
        'scenarios': all_alarm_scenarios,
        'detections': total_detections,
        'image_view_base64': annotated_base64,
        'video_frame_count': frame_number,
        'all_frame_alarms': all_frame_alarms
    }

"""
安全视频分析接口（adapt.md 契约）

路由前缀 /AI/video/security，与旧接口 /AI/realtime_analysis/v1/* 并存。
一个 id 对应一个算法任务；algorithmCode 分派行为 / 氯碱 / 水迹水汽。
"""
from __future__ import annotations

import base64
import logging
import os
import queue
import threading
import time

import cv2
import numpy as np
import requests
from flask import Blueprint, jsonify, request

import detect_behavior
import detect_chlor
import detect_image
import detect_water
from alarm_mapping import (
    ALGORITHM_CHLOR,
    BEHAVIOR_REQUIRED_CLASSES,
    BEHAVIOR_OBJECT_TO_SCENARIO,
    ENGINE_BEHAVIOR,
    ENGINE_CHLOR,
    ENGINE_WATER,
    algorithm_to_engine,
    build_engine_kwargs,
    image_unsupported_ids,
    image_unsupported_object_ids,
    normalize_pol_points,
    pick_alarm_code,
    split_behavior_ids,
    translate_object_class_ids,
)
from logger import inner_logger, outter_logger
from security_config import get_security_config
from task_manager import TaskManager, TaskSpec

security_bp = Blueprint("security", __name__, url_prefix="/AI/video/security")

# 惰性初始化（测试可直接替换）
_manager = None
_config = None
_config_lock = threading.Lock()
_manager_lock = threading.Lock()

# 告警投递队列：有界，满则丢弃（不重试）
_delivery_queue = queue.Queue(maxsize=64)
_delivery_lock = threading.Lock()
_delivery_thread = None

# 视频流探测超时（秒）
STREAM_PROBE_TIMEOUT = 3.0


def get_config():
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = get_security_config()
    return _config


# 模型类别名缓存：{engine: {模型类别ID: 名称}}，用于 addUrl 能力校验
_model_names_cache = {}
_model_names_lock = threading.Lock()


def _engine_model_path(engine):
    """按引擎取模型路径"""
    if engine == ENGINE_BEHAVIOR:
        return detect_behavior.load_config().get("yolo_model")
    if engine == ENGINE_CHLOR:
        return detect_chlor.load_config().get("chlor_model")
    if engine == ENGINE_WATER:
        return detect_water.load_config().get("water_model")
    return None


def get_model_names(engine):
    """
    读取模型自带类别名（带缓存）

    先用 torch.load 读 checkpoint 里的 names（快、不构建模型）；
    失败时退回 YOLO(path).names。
    """
    cached = _model_names_cache.get(engine)
    if cached is not None:
        return cached

    names = {}
    path = _engine_model_path(engine)
    if path and os.path.exists(path):
        try:
            import torch
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            model = ckpt.get("model") if isinstance(ckpt, dict) else None
            raw = getattr(model, "names", None)
            if raw:
                names = {int(k): str(v) for k, v in raw.items()}
        except Exception as e:
            inner_logger.warning(f"读取模型类别名失败({path}): {e}")

        if not names:
            try:
                from ultralytics import YOLO
                names = {int(k): str(v) for k, v in YOLO(path).names.items()}
            except Exception as e:
                inner_logger.warning(f"加载模型读取类别名失败({path}): {e}")

    with _model_names_lock:
        _model_names_cache[engine] = names
    return names


def supported_scenario_ids(engine, names):
    """
    模型支持的内部场景 ID 集合

    Returns:
        set[int]，模型类别未知时返回 None（跳过校验）
    """
    values = {str(v).strip().lower() for v in (names or {}).values()}
    if not values:
        return None

    if engine == ENGINE_BEHAVIOR:
        return {sid for sid, required in BEHAVIOR_REQUIRED_CLASSES.items() if required & values}

    if engine == ENGINE_CHLOR:
        from scenarios_chlor import CHLOR_NAME_TO_SCENARIO
        table = CHLOR_NAME_TO_SCENARIO
    elif engine == ENGINE_WATER:
        from scenarios_water import WATER_NAME_TO_SCENARIO
        table = WATER_NAME_TO_SCENARIO
    else:
        return None
    return {sid for name, sid in table.items() if name in values}


def _raw_object_id_scenario(algorithm_code, raw_id):
    """单个原始 objectClassId → 内部场景 ID；无法解析返回 None"""
    try:
        key = int(raw_id)
    except (TypeError, ValueError):
        return None
    try:
        code = int(algorithm_code)
    except (TypeError, ValueError):
        return None
    if code == 0:
        return BEHAVIOR_OBJECT_TO_SCENARIO.get(key)
    return key  # 氯碱/水迹水汽：objectClassId 与场景 ID 一致


def get_manager():
    global _manager
    if _manager is None:
        config = get_config()
        with _manager_lock:
            if _manager is None:
                _manager = create_task_manager(config)
    return _manager


# ==================== 纯函数层 ====================

def _bad(reason):
    """构建失败结果"""
    return None, reason


def build_task_spec(item):
    """
    把 addUrl 的单项入参校验并归一化成 TaskSpec

    Returns:
        (TaskSpec | None, 中文原因)
    """
    if not isinstance(item, dict):
        return _bad("任务项必须是对象")

    task_id = item.get("id")
    if task_id is None or str(task_id).strip() == "":
        return _bad("缺少 id")
    task_id = str(task_id)

    stream_url = item.get("streamUrl")
    stream_url = str(stream_url).strip() if stream_url else ""
    image_value = item.get("image") or ""
    image_value = str(image_value) if image_value else ""

    if not stream_url and not image_value:
        return _bad("缺少 streamUrl 或 image")

    algorithm_code = item.get("algorithmCode")
    engine = algorithm_to_engine(algorithm_code)
    if engine is None:
        return _bad(f"algorithmCode 不支持: {algorithm_code}")

    raw_object_ids = item.get("objectClassId") or []
    scenario_ids, invalid = translate_object_class_ids(algorithm_code, raw_object_ids)
    if invalid:
        return _bad(f"objectClassId 不支持: {invalid}")
    if not scenario_ids:
        return _bad("objectClassId 无可检测类别")

    # 单图模式：streamUrl 为空且提供 image 时生效（流优先）
    image_mode = not stream_url and bool(image_value)
    if image_mode:
        supported, _unsupported = image_unsupported_ids(algorithm_code, scenario_ids)
        if raw_object_ids:
            bad_raw = image_unsupported_object_ids(algorithm_code, raw_object_ids)
            if bad_raw:
                return _bad(f"单图模式不支持该类别(objectClassId): {bad_raw}")
        # 未显式指定类别时，自动收敛到单图可判定的类别
        scenario_ids = supported or scenario_ids

    # 模型能力校验：模型缺少某类时，显式请求该类别直接拒绝；
    # objectClassId 留空则自动收敛到模型支持的类别
    engine = algorithm_to_engine(algorithm_code)
    supported = supported_scenario_ids(engine, get_model_names(engine))
    if supported is not None:
        if raw_object_ids:
            raw_list = raw_object_ids if isinstance(raw_object_ids, (list, tuple)) else [raw_object_ids]
            bad_raw = [raw for raw in raw_list if _raw_object_id_scenario(algorithm_code, raw) not in supported]
            if bad_raw:
                return _bad(f"当前模型不支持该类别(objectClassId): {bad_raw}")
        else:
            scenario_ids = [sid for sid in scenario_ids if sid in supported] or scenario_ids


    pol_points = item.get("polPoints") or []
    detect_areas = normalize_pol_points(pol_points)

    callback_url = item.get("callBackUrl") or ""
    if callback_url:
        callback_url = str(callback_url)
        if not (callback_url.startswith("http://") or callback_url.startswith("https://")):
            return _bad("callBackUrl 必须是 http:// 或 https:// 开头")

    common_param = item.get("commonParam")
    if not isinstance(common_param, dict):
        common_param = {}

    spec = TaskSpec(
        task_id=task_id,
        stream_url=stream_url,
        algorithm_code=int(algorithm_code),
        scenario_ids=scenario_ids,
        detect_areas=detect_areas,
        pol_points=pol_points,
        do_push_stream=bool(item.get("doPushStream", False)),
        push_stream_url=str(item.get("pushStreamUrl") or ""),
        is_hw_stream=bool(item.get("isHwStream", False)),
        common_param=common_param,
        callback_url=callback_url,
        image=image_value if image_mode else "",
    )
    return spec, ""


def build_callback_payload(spec, alarm, engine):
    """
    组装回调 payload

    Returns:
        dict，或 None（无告警码，不推送）
    """
    if not isinstance(alarm, dict):
        return None

    counts = alarm.get("alarm_counts") or {}
    status_code = pick_alarm_code(engine, counts)
    if status_code is None:
        return None

    common_param = spec.common_param if isinstance(spec.common_param, dict) else {}

    return {
        "commonParam": common_param,
        "id": spec.task_id,
        "oriImg": alarm.get("ori_img") or "",
        "resultImg": alarm.get("alarm_img") or alarm.get("image_base64") or "",
        "statusCode": status_code,
        "timestamp": int(time.time()),
    }


def resize_image_b64(image_b64, width, height):
    """把 base64 jpg 缩放到指定尺寸；解码失败原样返回"""
    if not image_b64:
        return image_b64
    try:
        raw = np.frombuffer(base64.b64decode(image_b64), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            return image_b64
        resized = cv2.resize(img, (int(width), int(height)))
        ok, buf = cv2.imencode(".jpg", resized)
        if not ok:
            return image_b64
        return base64.b64encode(buf).decode("utf-8")
    except Exception as e:
        inner_logger.warning(f"告警图片缩放失败: {e}")
        return image_b64


def apply_debug_mode(snapshot):
    """按配置开关调试日志"""
    is_debug = bool((snapshot or {}).get("is_debug_mode", False))
    inner_logger.setLevel(logging.DEBUG if is_debug else logging.INFO)


# ==================== 真实 runner / preflight ====================

def _open_capture(stream_url):
    """打开视频源（便于测试替换）"""
    return cv2.VideoCapture(stream_url)


def _probe_stream(stream_url):
    """
    探测视频流能否打开（本地文件先判存在）

    cv2.VideoCapture 构造本身可能长时间阻塞，因此整体放进后台线程，
    最坏情况在 STREAM_PROBE_TIMEOUT 秒后放弃探测。
    """
    is_network = stream_url.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    if not is_network and not os.path.exists(stream_url):
        return False, f"视频文件不存在: {stream_url}"

    state = {}

    def _probe():
        cap = None
        try:
            cap = _open_capture(stream_url)
            deadline = time.time() + STREAM_PROBE_TIMEOUT
            while time.time() < deadline:
                if cap.isOpened():
                    state["ok"] = True
                    return
                time.sleep(0.1)
        except Exception as e:
            inner_logger.warning(f"视流探测异常: {e}")
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    worker = threading.Thread(target=_probe, name="StreamProbe", daemon=True)
    worker.start()
    worker.join(STREAM_PROBE_TIMEOUT)

    if state.get("ok"):
        return True, ""
    return False, "视频流打开失败"


def _make_runner(config):
    """构建真实 runner：按 algorithmCode 调引擎"""

    def runner(spec, stop_event, on_alarm, on_frame):
        engine = algorithm_to_engine(spec.algorithm_code)

        # 单图任务：执行一次即结束
        if getattr(spec, "image", ""):
            detect_image.run_single_image(spec, engine, on_alarm=on_alarm, on_frame=on_frame)
            return

        kwargs = build_engine_kwargs(engine, config.snapshot())

        if engine == ENGINE_BEHAVIOR:
            yolo_ids, videomae_ids = split_behavior_ids(spec.scenario_ids)
            detect_behavior.detect_video_combined_stream(
                spec.stream_url,
                detect_behavior.load_config().get("yolo_model"),
                yolo_ids,
                videomae_ids,
                detect_areas=spec.detect_areas,
                stop_event=stop_event,
                alarm_callback=on_alarm,
                frame_hook=on_frame,
                **kwargs
            )
        elif engine == ENGINE_CHLOR:
            detect_chlor.detect_video_chlor_stream(
                spec.stream_url,
                detect_chlor.load_config().get("chlor_model"),
                spec.scenario_ids,
                callback=on_alarm,
                detect_areas=spec.detect_areas,
                stop_event=stop_event,
                frame_hook=on_frame,
                **kwargs
            )
        elif engine == ENGINE_WATER:
            detect_water.detect_video_water_stream(
                spec.stream_url,
                detect_water.load_config().get("water_model"),
                spec.scenario_ids,
                callback=on_alarm,
                detect_areas=spec.detect_areas,
                stop_event=stop_event,
                frame_hook=on_frame,
                **kwargs
            )
        else:
            inner_logger.error(f"任务 {spec.task_id} 算法不支持: {spec.algorithm_code}")

    return runner


def _post_callback(url, payload):
    """实际发送回调（不重试）"""
    try:
        resp = requests.post(url, json=payload, timeout=5)
        if resp.status_code != 200:
            inner_logger.warning(f"告警回调失败: url={url}, status={resp.status_code}, body={resp.text[:200]}")
    except requests.RequestException as e:
        inner_logger.error(f"告警回调异常: url={url}, error={e}")


def _delivery_worker():
    """单消费者投递线程：网络 IO 不占用引擎线程"""
    while True:
        url, payload = _delivery_queue.get()
        try:
            _post_callback(url, payload)
        finally:
            _delivery_queue.task_done()


def _ensure_delivery_worker():
    global _delivery_thread
    with _delivery_lock:
        if _delivery_thread is None or not _delivery_thread.is_alive():
            _delivery_thread = threading.Thread(
                target=_delivery_worker, name="SecurityCallback-Thread", daemon=True
            )
            _delivery_thread.start()


def _enqueue_callback(spec, payload):
    """
    把回调放入有界队列

    Returns:
        bool: 是否入队成功（队列满或未配置回调地址时 False，不重试）
    """
    url = getattr(spec, "callback_url", "")
    if not url:
        return False

    if _delivery_queue.full():
        inner_logger.warning(f"告警回调队列已满，丢弃: id={getattr(spec, 'task_id', '')}")
        return False

    _ensure_delivery_worker()
    try:
        _delivery_queue.put_nowait((url, payload))
        return True
    except queue.Full:
        inner_logger.warning(f"告警回调队列已满，丢弃: id={getattr(spec, 'task_id', '')}")
        return False


def _deliver_alarm(spec, alarm, config):
    """把引擎告警转成契约回调并入队"""
    if not spec.callback_url:
        return

    engine = algorithm_to_engine(spec.algorithm_code)
    payload = build_callback_payload(spec, alarm, engine)
    if payload is None:
        # 无告警码（例如打架）：不推送
        return

    snapshot = config.snapshot()
    if payload["resultImg"]:
        payload["resultImg"] = resize_image_b64(
            payload["resultImg"], snapshot.get("pushFrameW", 1920), snapshot.get("pushFrameH", 1080)
        )

    _enqueue_callback(spec, payload)


def create_task_manager(config=None):
    """构建带真实 runner / preflight / 告警投递的任务管理器"""
    cfg = config or get_config()

    def alarm_handler(spec, alarm):
        _deliver_alarm(spec, alarm, cfg)

    def preflight(spec):
        if getattr(spec, "image", ""):
            return detect_image.preflight_image(spec.image)
        return _probe_stream(spec.stream_url)

    manager = TaskManager(
        runner=_make_runner(cfg),
        preflight=preflight,
        max_concurrency=lambda: cfg.snapshot().get("pipeConcurrency", 16),
        alarm_handler=alarm_handler,
    )
    apply_debug_mode(cfg.snapshot())
    return manager


# ==================== 路由 ====================

def _bad_request(message, **extra):
    body = {"message": message, "statusCode": 0}
    body.update(extra)
    return jsonify(body), 400


@security_bp.route("/addUrl", methods=["POST"])
def add_url():
    """批量添加视频分析任务"""
    payload = request.get_json(silent=True)
    if not isinstance(payload, list) or not payload:
        return _bad_request("请求参数错误", resultData=[])

    manager = get_manager()
    results = []
    for item in payload:
        raw_id = item.get("id", "") if isinstance(item, dict) else ""
        try:
            spec, reason = build_task_spec(item)
            if spec is None:
                results.append({"id": raw_id, "idMessage": reason, "success": False})
                continue
            ok, message = manager.add(spec)
            results.append({"id": spec.task_id, "idMessage": message, "success": bool(ok)})
        except Exception as e:
            inner_logger.error(f"addUrl 单项处理异常: id={raw_id}, error={e}")
            results.append({"id": raw_id, "idMessage": f"参数或启动异常: {e}", "success": False})

    return jsonify({"message": "请求成功", "resultData": results, "statusCode": 1}), 200


@security_bp.route("/stopUrl", methods=["POST"])
def stop_url():
    """批量停止任务"""
    payload = request.get_json(silent=True)
    if not isinstance(payload, list) or not payload:
        return _bad_request("请求参数错误", resultData=[])

    manager = get_manager()
    results = []
    for item in payload:
        task_id = item.get("id") if isinstance(item, dict) else None
        raw_id = str(task_id) if task_id is not None else ""
        if task_id is None or raw_id.strip() == "":
            results.append({"id": "", "idMessage": "缺少 id", "success": False})
            continue
        try:
            ok, message = manager.stop(raw_id)
            results.append({"id": raw_id, "idMessage": message, "success": bool(ok)})
        except Exception as e:
            inner_logger.error(f"stopUrl 单项处理异常: id={raw_id}, error={e}")
            results.append({"id": raw_id, "idMessage": f"停止异常: {e}", "success": False})

    return jsonify({"message": "请求成功", "resultData": results, "statusCode": 1}), 200


@security_bp.route("/heart", methods=["GET", "POST"])
def heart():
    """心跳"""
    return jsonify({"message": "请求成功", "statusCode": 1}), 200


@security_bp.route("/queryUrl", methods=["GET", "POST"])
def query_url():
    """查询运行中的任务"""
    return jsonify({"msg": "请求成功", "statusCode": 1, "resultData": get_manager().query()}), 200


@security_bp.route("/queryConfig", methods=["GET", "POST"])
def query_config():
    """查询运行配置"""
    return jsonify({"message": "请求成功", "statusCode": 1, "resultData": get_config().snapshot()}), 200


@security_bp.route("/modifyConfig", methods=["POST"])
def modify_config():
    """修改运行配置（部分更新）"""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not payload:
        return _bad_request("请求参数错误")

    config = get_config()
    ok, reason = config.update(payload)
    if not ok:
        outter_logger.warning(f"修改配置失败: {reason}")
        return _bad_request(reason)

    apply_debug_mode(config.snapshot())
    return jsonify({"message": "请求成功", "statusCode": 1}), 200

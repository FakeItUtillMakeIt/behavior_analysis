from flask import Flask, request, jsonify
import detect_behavior,detect_chlor
from detect_behavior import detect_video_combined_stream, download_videos, is_rtsp_url
from detect_chlor import detect_video_chlor_stream
from scenarios_behavior import ALARM_NAMES, YOLO_SCENARIO_IDS, VIDEOMAE_SCENARIO_IDS
from scenarios_chlor import CHLOR_ALARM_NAMES, YOLO_SCENARIO_CHLOR_IDS
import time
import os
import threading
import requests
from urllib.parse import urlparse
from logger import outter_logger, inner_logger


app = Flask(__name__)

# 加载配置
behavior_config = detect_behavior.load_config()
chlor_config = detect_chlor.load_config()
BEHAVIOR_YOLO_MODEL_PATH = behavior_config.get('yolo_model', './models/yolo/sevnce_cls13_1280_20260604.pt')
CHLOR_YOLO_MODEL_PATH= chlor_config.get('chlor_model','./models/yolo/chlor_cls4_20260317.pt')

# 管理活跃的流式检测任务
_active_streams = {}  # video -> {"stop_event": threading.Event, "start_time": float, "callback_url": str}
_active_streams_lock = threading.Lock()

# 管理活跃的氯碱流式检测任务
_active_chlor_streams = {}  # video -> {"stop_event": threading.Event, "start_time": float, "callback_url": str}
_active_chlor_streams_lock = threading.Lock()


def _heartbeat_worker():
    """全局心跳线程 - 每30秒向所有活跃任务的callback_url发送心跳"""
    while True:
        time.sleep(30)
        now = time.time()
        with _active_streams_lock:
            streams = list(_active_streams.items())
        with _active_chlor_streams_lock:
            chlor_streams = list(_active_chlor_streams.items())

        for video, task in streams:
            if task.get("callback_url") and not task["stop_event"].is_set():
                threading.Thread(
                    target=_push_to_callback,
                    args=(task["callback_url"], {"message": "请求成功", "statusCode": 1}),
                    daemon=True
                ).start()

        for video, task in chlor_streams:
            if task.get("callback_url") and not task["stop_event"].is_set():
                threading.Thread(
                    target=_push_to_callback,
                    args=(task["callback_url"], {"message": "请求成功", "statusCode": 1}),
                    daemon=True
                ).start()


# 启动全局心跳
threading.Thread(target=_heartbeat_worker, daemon=True).start()


def _push_to_callback(url, data):
    """向回调URL推送告警数据"""
    try:
        resp = requests.post(url, json=data, timeout=5)
        if resp.status_code != 200:
            inner_logger.warning(f"回调推送失败: url={url}, status={resp.status_code}, body={resp.text[:200]}")
        else:
            inner_logger.info(f"回调推送成功: url={url}")
    except requests.RequestException as e:
        inner_logger.error(f"回调推送异常: url={url}, error={e}")
    except Exception as e:
        inner_logger.error(f"回调推送未知异常: {e}")


@app.route('/AI/behavior_analysis/v1/detect', methods=['POST'])
def handle_detect():
    """
    统一检测接口（仅支持视频输入）
    
    请求格式:
    {
        "video": "path/rtsp://...",           // 视频路径（必填）
        "scenario_ids": [0,1,2,3,4,5,6,10,11],  // 可选，默认全部
        "detect_areas": [[x1,y1,x2,y2,x3,y3,x4,y4], ...]  // 可选，检测区域
    }
    
    场景ID说明:
        0-7:  YOLO + 场景检测（安全帽、工装等）
        10:   VideoMAE 行为识别（攀爬）
        11:   VideoMAE 行为识别（打架）
    
    detect_areas说明:
        - 为空或不传：全域检测
        - 格式：多边形顶点坐标列表，每个多边形8个值 [x1,y1,x2,y2,x3,y3,x4,y4]
        - 检测框中心点必须在区域内才会参与场景检测
    """
    try:
        if not request.is_json:
            return jsonify({
                "cost": 0,
                "statusCode": 1,
                "statusMsg": "输入必须是json格式",
                "result": {}
            }), 400
        
        data = request.get_json()
        outter_logger.info(f"Detect request: {data}")
        
        video = data.get("video")
        if not video:
            return jsonify({
                "cost": 0,
                "statusCode": 1,
                "statusMsg": "请提供 video 参数",
                "result": {}
            }), 400
        
        # 默认检测所有场景
        scenario_ids = data.get("scenario_ids", list(ALARM_NAMES.keys()))
        
        # 检测区域参数
        detect_areas = data.get("detect_areas", [])
        
        start_time = time.time()
        
        # 处理视频路径
        video_path = video
        if video.startswith(('http://', 'https://')):
            video_path = download_videos(video)
            if video_path is None:
                return jsonify({
                    "cost": 0,
                    "statusCode": 1,
                    "statusMsg": "视频下载失败",
                    "result": {}
                }), 500
        
        # 检查本地文件（RTSP流不需要检查文件存在）
        if not is_rtsp_url(video_path) and not os.path.exists(video_path):
            return jsonify({
                "cost": 0,
                "statusCode": 1,
                "statusMsg": f"视频文件不存在: {video_path}",
                "result": {}
            }), 400
        
        # 分离场景ID
        yolo_ids = [sid for sid in scenario_ids if sid in YOLO_SCENARIO_IDS]
        videomae_ids = [sid for sid in scenario_ids if sid in VIDEOMAE_SCENARIO_IDS]
        
        inner_logger.info(f"场景分配: YOLO={yolo_ids}, VideoMAE={videomae_ids}")
        
        # 并行流式检测
        detect_result = detect_video_combined_stream(
            video_path, BEHAVIOR_YOLO_MODEL_PATH, yolo_ids, videomae_ids, detect_areas=detect_areas
        )
        
        cost_time = time.time() - start_time
        
        # 构建响应
        result = {
            "array": [5] if detect_result['has_alarm'] else [4],
            "yolo_scenarios": detect_result['yolo_scenarios'],
            "behavior": detect_result['behavior'],
            "detections_count": detect_result['detections_count']
        }
        
        if detect_result['image_view_base64']:
            result["image_view_base64"] = detect_result['image_view_base64']
        
        response = {
            "cost": round(cost_time, 4),
            "statusCode": 0,
            "statusMsg": "success",
            "result": result
        }
        
        outter_logger.info(f"Detect response: cost={cost_time:.3f}s, alarm={detect_result['has_alarm']}")
        return jsonify(response), 200
        
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        outter_logger.error(error_msg)
        print(f"Error: {error_msg}")
        return jsonify({
            "cost": 0,
            "statusCode": 1,
            "statusMsg": f"请求数据异常: {str(e)}",
            "result": {}
        }), 500


@app.route('/AI/behavior_analysis/v1/detect_stream', methods=['POST'])
def handle_detect_stream():
    """
    异步流式检测接口
    
    请求格式:
    {
        "video": "rtsp://...",              // 视频流地址（必填）
        "scenario_ids": [0,1,2,3,4,5,6,10,11],  // 可选
        "detect_areas": [[x1,y1,x2,y2,x3,y3,x4,y4], ...]  // 可选，检测区域
        "callback_url": "http://...",       // 可选，告警回调地址
    }
    
    返回: 立即返回任务已启动
    """
    try:
        if not request.is_json:
            return jsonify({
                "statusCode": 1,
                "statusMsg": "输入必须是json格式",
                "result": {}
            }), 400
        
        data = request.get_json()
        outter_logger.info(f"Stream detect request: {data}")
        
        video = data.get("video")
        if not video:
            return jsonify({
                "statusCode": 1,
                "statusMsg": "请提供 video 参数",
                "result": {}
            }), 400
        
        scenario_ids = data.get("scenario_ids", list(ALARM_NAMES.keys()))
        detect_areas = data.get("detect_areas", [])
        
        callback_url = data.get("callback_url", "")
        if callback_url:
            parsed = urlparse(callback_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                return jsonify({
                    "statusCode": 1,
                    "statusMsg": "callback_url 格式无效，须为 http:// 或 https:// 开头",
                    "result": {}
                }), 400
            outter_logger.info(f"回调URL已设置: {callback_url}")

        yolo_ids = [sid for sid in scenario_ids if sid in YOLO_SCENARIO_IDS]
        videomae_ids = [sid for sid in scenario_ids if sid in VIDEOMAE_SCENARIO_IDS]

        stop_event = threading.Event()

        with _active_streams_lock:
            _active_streams[video] = {
                "stop_event": stop_event,
                "start_time": time.time(),
                "callback_url": callback_url
            }
            outter_logger.info(f"流式检测任务已注册: {video}, 当前活跃任务数: {len(_active_streams)}")

        def alert_callback(frame_info):
            if callback_url and frame_info.get('has_alarm', False):
                alarm_data = {
                    "type": frame_info.get('type', 'alarm'),
                    "video": video,
                    "frame": frame_info.get('frame', 0),
                    "timestamp": time.time()
                }
                if 'behavior' in frame_info:
                    alarm_data["behavior"] = frame_info['behavior']
                if 'scenarios' in frame_info:
                    alarm_data["scenarios"] = frame_info['scenarios']
                if 'detection_count' in frame_info:
                    alarm_data["detection_count"] = frame_info['detection_count']

                threading.Thread(target=_push_to_callback, args=(callback_url, alarm_data), daemon=True).start()

        def alarm_fused_callback(alarm_data):
            if callback_url and alarm_data.get('alarm_img'):
                threading.Thread(target=_push_to_callback, args=(callback_url, alarm_data), daemon=True).start()

        def detect_worker():
            try:
                detect_video_combined_stream(
                    video, BEHAVIOR_YOLO_MODEL_PATH, yolo_ids, videomae_ids,
                    callback=alert_callback, detect_areas=detect_areas,
                    stop_event=stop_event, alarm_callback=alarm_fused_callback
                )
                outter_logger.info(f"流式检测任务已完成: {video}")
            finally:
                with _active_streams_lock:
                    _active_streams.pop(video, None)
                    outter_logger.info(f"流式检测任务已清理: {video}, 剩余活跃任务数: {len(_active_streams)}")

        threading.Thread(target=detect_worker, daemon=True).start()

        return jsonify({
            "statusCode": 0,
            "statusMsg": "success",
            "result": {"video": video}
        }), 200
        
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        outter_logger.error(error_msg)
        return jsonify({
            "statusCode": 1,
            "statusMsg": f"请求数据异常: {str(e)}",
            "result": {}
        }), 500


@app.route('/AI/behavior_analysis/v1/stop', methods=['POST'])
def handle_stop():
    """
    停止正在进行的流式检测任务
    
    请求格式:
    {
        "video": "rtsp://..."  // 要停止的视频流地址
    }
    
    响应:
    {
        "statusCode": 0,
        "statusMsg": "success",
        "result": {"stopped": true}
    }
    """
    try:
        if not request.is_json:
            return jsonify({
                "statusCode": 1,
                "statusMsg": "输入必须是json格式",
                "result": {}
            }), 400

        data = request.get_json()
        video = data.get("video")

        if not video:
            return jsonify({
                "statusCode": 1,
                "statusMsg": "请提供 video 参数",
                "result": {}
            }), 400

        with _active_streams_lock:
            task = _active_streams.get(video)
            if task is None:
                return jsonify({
                    "statusCode": 1,
                    "statusMsg": f"未找到活跃的流式检测任务: {video}",
                    "result": {}
                }), 404

            task["stop_event"].set()
            outter_logger.info(f"流式检测停止请求已发送: {video}")

        return jsonify({
            "statusCode": 0,
            "statusMsg": "success",
            "result": {"stopped": True}
        }), 200

    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        outter_logger.error(error_msg)
        return jsonify({
            "statusCode": 1,
            "statusMsg": f"停止请求处理异常: {str(e)}",
            "result": {}
        }), 500


@app.route('/AI/behavior_analysis/v1/scenarios', methods=['GET'])
def get_scenarios():
    """获取支持的场景列表"""
    scenarios = []
    for scenario_id, name in ALARM_NAMES.items():
        scenarios.append({
            "id": scenario_id,
            "name": name,
            "type": "yolo" if scenario_id in YOLO_SCENARIO_IDS else "videomae"
        })
    return jsonify({
        "statusCode": 0,
        "result": {
            "scenarios": scenarios
        }
    }), 200

@app.route('/AI/chlor_analysis/v1/detect_stream', methods=['POST'])
def handle_chlor_detect_stream():
    """
    氯碱异步流式检测接口

    请求格式:
    {
        "video": "rtsp://...",
        "scenario_ids": [0,1,2,3],
        "detect_areas": [[x1,y1,x2,y2,x3,y3,x4,y4], ...],
        "callback_url": "http://..."
    }
    """
    try:
        if not request.is_json:
            return jsonify({
                "statusCode": 1,
                "statusMsg": "输入必须是json格式",
                "result": {}
            }), 400

        data = request.get_json()
        outter_logger.info(f"Chlor stream detect request: {data}")

        video = data.get("video")
        if not video:
            return jsonify({
                "statusCode": 1,
                "statusMsg": "请提供 video 参数",
                "result": {}
            }), 400

        scenario_ids = data.get("scenario_ids", list(CHLOR_ALARM_NAMES.keys()))
        detect_areas = data.get("detect_areas", [])

        for sid in scenario_ids:
            if sid not in YOLO_SCENARIO_CHLOR_IDS:
                return jsonify({
                    "statusCode": 1,
                    "statusMsg": f"无效的场景ID: {sid}，氯碱场景ID范围为 {YOLO_SCENARIO_CHLOR_IDS}",
                    "result": {}
                }), 400

        callback_url = data.get("callback_url", "")
        if callback_url:
            parsed = urlparse(callback_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                return jsonify({
                    "statusCode": 1,
                    "statusMsg": "callback_url 格式无效，须为 http:// 或 https:// 开头",
                    "result": {}
                }), 400
            outter_logger.info(f"氯碱回调URL已设置: {callback_url}")

        stop_event = threading.Event()

        with _active_chlor_streams_lock:
            _active_chlor_streams[video] = {
                "stop_event": stop_event,
                "start_time": time.time(),
                "callback_url": callback_url
            }
            outter_logger.info(f"氯碱流式检测任务已注册: {video}, 当前活跃任务数: {len(_active_chlor_streams)}")

        def alert_callback(frame_info):
            if callback_url and frame_info.get('has_alarm', False):
                alarm_data = {
                    "type": "chlor_alarm",
                    "video": video,
                    "frame": frame_info.get('frame', 0),
                    "timestamp": time.time()
                }
                if 'scenarios' in frame_info:
                    alarm_data["scenarios"] = frame_info['scenarios']
                if 'detection_count' in frame_info:
                    alarm_data["detection_count"] = frame_info['detection_count']
                if 'image_base64' in frame_info:
                    alarm_data["alarm_img"] = frame_info['image_base64']

                threading.Thread(target=_push_to_callback, args=(callback_url, alarm_data), daemon=True).start()

        def detect_worker():
            try:
                detect_video_chlor_stream(
                    video, CHLOR_YOLO_MODEL_PATH, scenario_ids,
                    callback=alert_callback, detect_areas=detect_areas,
                    stop_event=stop_event
                )
                outter_logger.info(f"氯碱流式检测任务已完成: {video}")
            finally:
                with _active_chlor_streams_lock:
                    _active_chlor_streams.pop(video, None)
                    outter_logger.info(f"氯碱流式检测任务已清理: {video}, 剩余活跃任务数: {len(_active_chlor_streams)}")

        threading.Thread(target=detect_worker, daemon=True).start()

        return jsonify({
            "statusCode": 0,
            "statusMsg": "success",
            "result": {"video": video}
        }), 200

    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        outter_logger.error(error_msg)
        return jsonify({
            "statusCode": 1,
            "statusMsg": f"请求数据异常: {str(e)}",
            "result": {}
        }), 500


@app.route('/AI/chlor_analysis/v1/stop', methods=['POST'])
def handle_chlor_stop():
    """
    停止正在进行的氯碱流式检测任务

    请求格式:
    {
        "video": "rtsp://..."
    }
    """
    try:
        if not request.is_json:
            return jsonify({
                "statusCode": 1,
                "statusMsg": "输入必须是json格式",
                "result": {}
            }), 400

        data = request.get_json()
        video = data.get("video")

        if not video:
            return jsonify({
                "statusCode": 1,
                "statusMsg": "请提供 video 参数",
                "result": {}
            }), 400

        with _active_chlor_streams_lock:
            task = _active_chlor_streams.get(video)
            if task is None:
                return jsonify({
                    "statusCode": 1,
                    "statusMsg": f"未找到活跃的氯碱流式检测任务: {video}",
                    "result": {}
                }), 404

            task["stop_event"].set()
            outter_logger.info(f"氯碱流式检测停止请求已发送: {video}")

        return jsonify({
            "statusCode": 0,
            "statusMsg": "success",
            "result": {"stopped": True}
        }), 200

    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        outter_logger.error(error_msg)
        return jsonify({
            "statusCode": 1,
            "statusMsg": f"停止请求处理异常: {str(e)}",
            "result": {}
        }), 500


@app.route('/AI/chlor_analysis/v1/scenarios', methods=['GET'])
def handle_chlor_scenarios():
    """获取氯碱支持的场景列表"""
    scenarios = []
    for sc_id, name in CHLOR_ALARM_NAMES.items():
        scenarios.append({
            "id": sc_id,
            "name": name
        })
    return jsonify({
        "statusCode": 0,
        "result": {
            "scenarios": scenarios
        }
    }), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10235, debug=False, threaded=True)

#氯碱场景检测

from ultralytics import YOLO
import json,numpy as np
import base64
import cv2
import os
import torch
import threading,time,requests
from PIL import Image
from logger import inner_logger
from drawing_utils import draw_alarm_frame
from scenarios_chlor import load_scenario_config


_chlor_config=None
def load_config():
    """加载配置文件"""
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
                "yolo_model": "./models/yolo/sevnce_cls13_1280_20260604.pt"
            }
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for key in ['yolo_model']:
        if key in _chlor_config and not os.path.isabs(_chlor_config[key]):
            _chlor_config[key] = os.path.join(project_root, _chlor_config[key].lstrip('./'))
    
    # 加载场景检测配置（聚集、睡岗、离岗阈值）
    load_scenario_config(_chlor_config)
    
    return _chlor_config

def detect_video_chlor_stream(video_path,chlor_model_path,scenario_ids, callback=None, detect_areas=None, stop_event=None):
    chlor_model = YOLO(chlor_model_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        inner_logger.error(f"无法打开视频: {video_path}")
        return None
    
    video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    is_rtsp = is_rtsp_url(video_path)
    
    skip_frame = 3
    frame_number = 0
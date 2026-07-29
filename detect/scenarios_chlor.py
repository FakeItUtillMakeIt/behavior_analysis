import numpy as np
from logger import inner_logger as logger


_crystal_thresh = 0.5
_fire_thresh = 0.5
_smoking_thresh = 0.5
_hose_thresh = 0.5
def load_scenario_config(config=None):
    """加载场景检测配置"""
    global _station_detector, _person_gather_min_count, _sleeping_threshold, _absent_threshold
    
    if config:
        _crystal_thresh = config.get('crystal_thresh', 0.5)
        _fire_thresh = config.get('fire_thresh', 0.5)
        _smoking_thresh = config.get('smoking_thresh', 0.5)
        _hose_thresh = config.get('hose_thresh', 0.5)
    
CRYSTAL = 0
FIRE =1
SMOKING=2
HOSE=3

CHLOR_ALARM_NAMES={
    CRYSTAL:"结晶",
    FIRE:"焰火",
    SMOKING:"烟雾",
    HOSE:"软管"
}

YOLO_SCENARIO_CHLOR_IDS = [0,1,2,3]
import numpy as np
from logger import inner_logger as logger


# 配置阈值
_crystal_thresh = 0.5
_fire_thresh = 0.5
_smoking_thresh = 0.5
_hose_thresh = 0.5


# 模型类别名 → 场景 ID（场景 ID 与 adapt.md 的 objectClassId 口径一致）
CHLOR_NAME_TO_SCENARIO = {
    "crystallize": 0,
    "fire": 1,
    "smoke": 2,
    "hose": 3,
    "hose_hose": 3,
}

# 兼容旧名
CHLOR_NAME_TO_ID = CHLOR_NAME_TO_SCENARIO


def build_class_map(names):
    """
    根据模型自带的类别名生成「模型类别 ID → 场景 ID」映射

    这样换模型时类别顺序变化、类别被裁剪（例如只剩 fire/smoke）都不需要改代码。

    Args:
        names: model.names，形如 {0: 'fire', 1: 'smoke'}

    Returns:
        dict: {模型类别ID: 场景ID}
    """
    class_map = {}
    for class_id, name in (names or {}).items():
        key = str(name).strip().lower()
        if key in CHLOR_NAME_TO_SCENARIO:
            class_map[int(class_id)] = CHLOR_NAME_TO_SCENARIO[key]
        else:
            logger.warning(f"氯碱模型类别名未识别，已忽略: id={class_id}, name={name}")
    return class_map


def _apply_class_thresholds(raw):
    """class_thresholds 覆盖对应的场景阈值（支持类别名或数字键）"""
    global _crystal_thresh, _fire_thresh, _smoking_thresh, _hose_thresh
    if not isinstance(raw, dict):
        return
    targets = {
        0: "_crystal_thresh",
        1: "_fire_thresh",
        2: "_smoking_thresh",
        3: "_hose_thresh",
    }
    for key, value in raw.items():
        try:
            conf = float(value)
        except (TypeError, ValueError):
            continue
        if isinstance(key, str) and key in CHLOR_NAME_TO_ID:
            class_id = CHLOR_NAME_TO_ID[key]
        else:
            try:
                class_id = int(key)
            except (TypeError, ValueError):
                continue
        if class_id == 0:
            _crystal_thresh = conf
        elif class_id == 1:
            _fire_thresh = conf
        elif class_id == 2:
            _smoking_thresh = conf
        elif class_id == 3:
            _hose_thresh = conf


def load_scenario_config(config=None):
    """加载氯碱场景检测配置"""
    global _crystal_thresh, _fire_thresh, _smoking_thresh, _hose_thresh, _confirm_frames
    
    if config:
        _crystal_thresh = config.get('crystal_thresh', 0.5)
        _fire_thresh = config.get('fire_thresh', 0.5)
        _smoking_thresh = config.get('smoking_thresh', 0.5)
        _hose_thresh = config.get('hose_thresh', 0.5)
        _apply_class_thresholds(config.get('class_thresholds'))
        _confirm_frames = parse_confirm_frames(config.get('confirm_frames'))


# 类别ID常量
CRYSTAL = 0
FIRE = 1
SMOKING = 2
HOSE = 3

CHLOR_ALARM_NAMES = {
    CRYSTAL: "结晶",
    FIRE: "火焰",
    SMOKING: "烟雾",
    HOSE: "软管"
}

# 每个场景对应的YOLO检测类别ID（与场景ID一致）
SCENARIO_TO_CLASS = {
    CRYSTAL: 0,
    FIRE: 1,
    SMOKING: 2,
    HOSE: 3
}

# 每个场景的置信度阈值
SCENARIO_THRESHOLDS = {
    CRYSTAL: 0.5,
    FIRE: 0.5,
    SMOKING: 0.5,
    HOSE: 0.5
}

YOLO_SCENARIO_CHLOR_IDS = [0, 1, 2, 3]

# 连续确认帧数：{场景ID: N}
_confirm_frames = {}


def parse_confirm_frames(raw):
    result = {}
    if not isinstance(raw, dict):
        return result
    name_to_id = {v: k for k, v in CHLOR_ALARM_NAMES.items()}
    for key, value in raw.items():
        try:
            need = int(value)
        except (TypeError, ValueError):
            continue
        if isinstance(key, str) and key in name_to_id:
            sid = name_to_id[key]
        elif isinstance(key, str) and key in CHLOR_NAME_TO_SCENARIO:
            sid = CHLOR_NAME_TO_SCENARIO[key]
        else:
            try:
                sid = int(key)
            except (TypeError, ValueError):
                continue
        result[sid] = max(1, need)
    return result


def _apply_confirm(scenario_id, count, confirm_state):
    """连续帧确认：连续命中才保留计数，漏一帧清零"""
    if confirm_state is None:
        return count
    need = _confirm_frames.get(scenario_id, 1)
    if need <= 1:
        return count
    if count > 0:
        confirm_state[scenario_id] = confirm_state.get(scenario_id, 0) + 1
    else:
        confirm_state[scenario_id] = 0
    if confirm_state[scenario_id] < need:
        return 0
    return count


def check_crystal(all_dets):
    """结晶检测"""
    logger.debug("check crystal")
    count = 0
    for det in all_dets:
        if len(det) < 6:
            continue
        cls = int(det[5])
        conf = float(det[4])
        if cls == CRYSTAL and conf >= _crystal_thresh:
            count += 1
    return count


def check_fire(all_dets):
    """火焰检测"""
    logger.debug("check fire")
    count = 0
    for det in all_dets:
        if len(det) < 6:
            continue
        cls = int(det[5])
        conf = float(det[4])
        if cls == FIRE and conf >= _fire_thresh:
            count += 1
    return count


def check_smoking(all_dets):
    """烟雾检测"""
    logger.debug("check smoke")
    count = 0
    for det in all_dets:
        if len(det) < 6:
            continue
        cls = int(det[5])
        conf = float(det[4])
        if cls == SMOKING and conf >= _smoking_thresh:
            count += 1
    return count


def check_hose(all_dets):
    """软管检测"""
    logger.debug("check hose")
    count = 0
    for det in all_dets:
        if len(det) < 6:
            continue
        cls = int(det[5])
        conf = float(det[4])
        if cls == HOSE and conf >= _hose_thresh:
            count += 1
    return count


# 告警映射
CHLOR_ALARM_MAP = {
    CRYSTAL: check_crystal,
    FIRE: check_fire,
    SMOKING: check_smoking,
    HOSE: check_hose,
}


def get_threshold(scenario_id):
    """获取场景对应的置信度阈值"""
    if scenario_id == CRYSTAL:
        return _crystal_thresh
    elif scenario_id == FIRE:
        return _fire_thresh
    elif scenario_id == SMOKING:
        return _smoking_thresh
    elif scenario_id == HOSE:
        return _hose_thresh
    return 0.5


def run_chlor_scenario_checks(all_dets, scenario_ids, class_map=None, confirm_state=None):
    """
    执行氯碱场景检测

    Args:
        all_dets: 所有检测结果，每个格式为 [x1, y1, x2, y2, conf, cls]
        scenario_ids: 要执行的场景ID列表
        class_map: {模型类别ID: 场景ID}，由 build_class_map(model.names) 生成；
                   None 时按旧约定认为模型类别 ID 与场景 ID 一致
        confirm_state: 每任务独立的连续确认状态；None（单图）时不做连续确认

    Returns:
        dict: 检测结果 {scenario_id: count}
    """
    results = {}
    for scenario_id in scenario_ids:
        if scenario_id in CHLOR_ALARM_MAP:
            check_func = CHLOR_ALARM_MAP[scenario_id]
            try:
                if class_map is None:
                    count = check_func(all_dets)
                else:
                    threshold = get_threshold(scenario_id)
                    count = 0
                    for det in all_dets:
                        if len(det) < 6:
                            continue
                        if class_map.get(int(det[5])) != scenario_id:
                            continue
                        if float(det[4]) >= threshold:
                            count += 1
                count = _apply_confirm(scenario_id, count, confirm_state)
                results[scenario_id] = count
                if count > 0:
                    logger.warning(f"氯碱场景告警: {CHLOR_ALARM_NAMES.get(scenario_id, 'unknown')} (id={scenario_id}), count={count}")
                else:
                    logger.debug(f"Chlor scenario {scenario_id} ({CHLOR_ALARM_NAMES.get(scenario_id, 'unknown')}): {count}")
            except Exception as e:
                logger.error(f"Chlor scenario {scenario_id} check error: {e}")
                results[scenario_id] = 0
        else:
            logger.warning(f"Unknown chlor scenario ID: {scenario_id}")
            results[scenario_id] = 0
    return results


def get_chlor_alarm_summary(results):
    """
    获取氯碱告警摘要

    Args:
        results: 检测结果字典

    Returns:
        dict: 告警摘要 {scenario_name: count}
    """
    summary = {}
    for scenario_id, count in results.items():
        if count > 0:
            name = CHLOR_ALARM_NAMES.get(scenario_id, f"chlor_scenario_{scenario_id}")
            summary[name] = count
    return summary
"""
水迹水汽场景检测

algorithmCode=6：0 水迹、1 水汽。
"""
from logger import inner_logger as logger


# 配置阈值
_water_thresh = 0.5
_steam_thresh = 0.5


# 模型类别名 → 场景 ID（water_steam.pt 的类别为 water / smoke）
WATER_NAME_TO_SCENARIO = {
    "water": 0,
    "smoke": 1,
    "steam": 1,
}

# 兼容旧名
WATER_NAME_TO_ID = WATER_NAME_TO_SCENARIO


def build_class_map(names):
    """
    根据模型类别名生成「模型类别 ID → 场景 ID」映射

    Args:
        names: model.names，形如 {0: 'water', 1: 'smoke'}
    """
    class_map = {}
    for class_id, name in (names or {}).items():
        key = str(name).strip().lower()
        if key in WATER_NAME_TO_SCENARIO:
            class_map[int(class_id)] = WATER_NAME_TO_SCENARIO[key]
        else:
            logger.warning(f"水迹水汽模型类别名未识别，已忽略: id={class_id}, name={name}")
    return class_map


def _apply_class_thresholds(raw):
    """class_thresholds 覆盖对应的场景阈值（支持类别名或数字键）"""
    global _water_thresh, _steam_thresh
    if not isinstance(raw, dict):
        return
    for key, value in raw.items():
        try:
            conf = float(value)
        except (TypeError, ValueError):
            continue
        if isinstance(key, str) and key in WATER_NAME_TO_ID:
            class_id = WATER_NAME_TO_ID[key]
        else:
            try:
                class_id = int(key)
            except (TypeError, ValueError):
                continue
        if class_id == 0:
            _water_thresh = conf
        elif class_id == 1:
            _steam_thresh = conf


def load_scenario_config(config=None):
    """加载水迹水汽场景检测配置"""
    global _water_thresh, _steam_thresh, _confirm_frames

    if config:
        _water_thresh = config.get('water_thresh', 0.5)
        _steam_thresh = config.get('steam_thresh', 0.5)
        _apply_class_thresholds(config.get('class_thresholds'))
        _confirm_frames = parse_confirm_frames(config.get('confirm_frames'))


# 类别ID常量
WATER_TRACE = 0
STEAM = 1

WATER_ALARM_NAMES = {
    WATER_TRACE: "水迹",
    STEAM: "水汽",
}

# 每个场景对应的YOLO检测类别ID（与场景ID一致）
SCENARIO_TO_CLASS = {
    WATER_TRACE: 0,
    STEAM: 1,
}

# 每个场景的置信度阈值
SCENARIO_THRESHOLDS = {
    WATER_TRACE: 0.5,
    STEAM: 0.5,
}

WATER_SCENARIO_IDS = [0, 1]

# 连续确认帧数：{场景ID: N}
_confirm_frames = {}


def parse_confirm_frames(raw):
    result = {}
    if not isinstance(raw, dict):
        return result
    name_to_id = {v: k for k, v in WATER_ALARM_NAMES.items()}
    for key, value in raw.items():
        try:
            need = int(value)
        except (TypeError, ValueError):
            continue
        if isinstance(key, str) and key in name_to_id:
            sid = name_to_id[key]
        elif isinstance(key, str) and key in WATER_NAME_TO_SCENARIO:
            sid = WATER_NAME_TO_SCENARIO[key]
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


def check_water(all_dets):
    """水迹检测"""
    logger.debug("check water")
    count = 0
    for det in all_dets:
        if len(det) < 6:
            continue
        cls = int(det[5])
        conf = float(det[4])
        if cls == WATER_TRACE and conf >= _water_thresh:
            count += 1
    return count


def check_steam(all_dets):
    """水汽检测"""
    logger.debug("check steam")
    count = 0
    for det in all_dets:
        if len(det) < 6:
            continue
        cls = int(det[5])
        conf = float(det[4])
        if cls == STEAM and conf >= _steam_thresh:
            count += 1
    return count


# 告警映射
WATER_ALARM_MAP = {
    WATER_TRACE: check_water,
    STEAM: check_steam,
}


def get_threshold(scenario_id):
    """获取场景对应的置信度阈值"""
    if scenario_id == WATER_TRACE:
        return _water_thresh
    elif scenario_id == STEAM:
        return _steam_thresh
    return 0.5


def run_water_scenario_checks(all_dets, scenario_ids, class_map=None, confirm_state=None):
    """
    执行水迹水汽场景检测

    Args:
        all_dets: 所有检测结果，每个格式为 [x1, y1, x2, y2, conf, cls]
        scenario_ids: 要执行的场景ID列表
        class_map: {模型类别ID: 场景ID}，由 build_class_map(model.names) 生成；
                   None 时按旧约定认为模型类别 ID 与场景 ID 一致

    Returns:
        dict: 检测结果 {scenario_id: count}
    """
    results = {}
    for scenario_id in scenario_ids:
        if scenario_id in WATER_ALARM_MAP:
            check_func = WATER_ALARM_MAP[scenario_id]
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
                    logger.warning(f"水迹水汽告警: {WATER_ALARM_NAMES.get(scenario_id, 'unknown')} (id={scenario_id}), count={count}")
                else:
                    logger.debug(f"Water scenario {scenario_id} ({WATER_ALARM_NAMES.get(scenario_id, 'unknown')}): {count}")
            except Exception as e:
                logger.error(f"Water scenario {scenario_id} check error: {e}")
                results[scenario_id] = 0
        else:
            logger.warning(f"Unknown water scenario ID: {scenario_id}")
            results[scenario_id] = 0
    return results


def get_water_alarm_summary(results):
    """
    获取水迹水汽告警摘要

    Args:
        results: 检测结果字典

    Returns:
        dict: 告警摘要 {scenario_name: count}
    """
    summary = {}
    for scenario_id, count in results.items():
        if count > 0:
            name = WATER_ALARM_NAMES.get(scenario_id, f"water_scenario_{scenario_id}")
            summary[name] = count
    return summary

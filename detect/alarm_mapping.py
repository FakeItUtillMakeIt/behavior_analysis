"""
告警映射与参数归一化

对应 adapt.md 的 algorithmCode / objectClassId / polPoints 与内部场景 ID、告警码之间的映射。
本模块只做纯数据转换，不依赖模型与视频流。
"""
from __future__ import annotations

# ==================== algorithmCode ====================
ALGORITHM_BEHAVIOR = 0   # 人体行为
ALGORITHM_CHLOR = 5      # 氯碱场景（烟火）
ALGORITHM_WATER = 6      # 水迹水汽检测
ALGORITHM_RELATION = 7   # 关系（暂不支持）

ENGINE_BEHAVIOR = "behavior"
ENGINE_CHLOR = "chlor"
ENGINE_WATER = "water"

_ALGORITHM_TO_ENGINE = {
    ALGORITHM_BEHAVIOR: ENGINE_BEHAVIOR,
    ALGORITHM_CHLOR: ENGINE_CHLOR,
    ALGORITHM_WATER: ENGINE_WATER,
}

# ==================== objectClassId ↔ 内部场景 ID ====================
# algorithmCode=0 时的 objectClassId 语义（见 adapt.md）
BEHAVIOR_OBJECT_TO_SCENARIO = {
    0: 0,    # 人员入侵
    1: 7,    # 聚集
    2: 1,    # 未戴安全帽
    3: 2,    # 未穿工作服
    4: 8,    # 睡岗
    5: 9,    # 离岗
    6: 10,   # 攀爬（VideoMAE）
    9: 3,    # 打电话
    10: 4,   # 抽烟
    13: 5,   # 摔倒
    14: 6,   # 未戴安全带
}

# algorithmCode=5 氯碱：objectClassId 与内部场景 ID 一致
CHLOR_OBJECT_TO_SCENARIO = {
    0: 0,    # 结晶
    1: 1,    # 火焰
    2: 2,    # 烟雾
    3: 3,    # 软管断流
}

# algorithmCode=6 水迹水汽：objectClassId 与内部场景 ID 一致
WATER_OBJECT_TO_SCENARIO = {
    0: 0,    # 水迹
    1: 1,    # 水汽
}

_OBJECT_TO_SCENARIO = {
    ALGORITHM_BEHAVIOR: BEHAVIOR_OBJECT_TO_SCENARIO,
    ALGORITHM_CHLOR: CHLOR_OBJECT_TO_SCENARIO,
    ALGORITHM_WATER: WATER_OBJECT_TO_SCENARIO,
}

# ==================== 内部场景 ID → 告警码 ====================
# 见 adapt.md 告警码
SCENARIO_TO_ALARM_CODE = {
    0: 103,   # 入侵
    1: 40,    # 未戴安全帽
    2: 39,    # 未穿工作服
    3: 41,    # 电话
    4: 42,    # 抽烟
    5: 45,    # 摔倒
    6: 52,    # 未戴安全带
    7: 101,   # 聚集
    8: 102,   # 睡岗
    9: 104,   # 离岗
    10: 105,  # 攀爬
    # 11 打架：adapt.md 未定义告警码，不推送
}

CHLOR_ALARM_CODE = {
    0: 57,    # 结晶
    1: 54,    # 火焰
    2: 55,    # 烟雾
    3: 56,    # 软管断流
}

WATER_ALARM_CODE = {
    0: 180,   # 水迹
    1: 181,   # 水汽
}

_ENGINE_ALARM_CODE = {
    ENGINE_BEHAVIOR: SCENARIO_TO_ALARM_CODE,
    ENGINE_CHLOR: CHLOR_ALARM_CODE,
    ENGINE_WATER: WATER_ALARM_CODE,
}

# 行为告警码优先级：一帧多场景命中时取首个
ALARM_CODE_PRIORITY = [103, 40, 39, 41, 42, 45, 52, 101, 102, 104, 105]

# VideoMAE 场景 ID
BEHAVIOR_VIDEOMAE_IDS = [10, 11]

# 行为场景判定所需的模型类别（满足任一即可），用于换模型后的能力校验
BEHAVIOR_REQUIRED_CLASSES = {
    0: {"person"},                     # 人员入侵
    1: {"head", "helmet"},             # 未戴安全帽
    2: {"clothes_red", "clothes_gray", "clothes_yellow",
        "clothes_blue", "clothes_similar", "clothes_reflective"},  # 未穿工装
    3: {"phone"},                      # 打电话
    4: {"smoking"},                    # 抽烟
    5: {"down"},                       # 跌倒
    6: {"safety_belt"},                # 未戴安全带
    7: {"person"},                     # 聚集
    8: {"sleeping"},                   # 睡岗
    9: {"person"},                     # 离岗
}

# 单图模式不支持的内部场景 ID：
#   8 睡岗 / 9 离岗 依赖岗位历史，10 攀爬 / 11 打架 依赖视频片段
IMAGE_UNSUPPORTED_SCENARIO_IDS = {8, 9, 10, 11}


def algorithm_to_engine(algorithm_code):
    """algorithmCode 转引擎名，不支持返回 None"""
    try:
        return _ALGORITHM_TO_ENGINE.get(int(algorithm_code))
    except (TypeError, ValueError):
        return None


def translate_object_class_ids(algorithm_code, object_class_ids):
    """
    objectClassId 转内部场景 ID

    Returns:
        (有效内部场景 ID 列表, 无效的原始值列表)
        传入空列表表示该算法下全部类别。
    """
    try:
        key = int(algorithm_code)
    except (TypeError, ValueError):
        return [], []
    mapping = _OBJECT_TO_SCENARIO.get(key, {})
    if not mapping:
        return [], []

    if object_class_ids is None:
        return list(mapping.values()), []

    # 标量按单值处理（上游常把 [2] 写成 2）
    if not isinstance(object_class_ids, (list, tuple)):
        object_class_ids = [object_class_ids]

    if not object_class_ids:
        return list(mapping.values()), []

    valid = []
    invalid = []
    for raw in object_class_ids:
        try:
            key = int(raw)
        except (TypeError, ValueError):
            invalid.append(raw)
            continue
        if key in mapping:
            scenario_id = mapping[key]
            if scenario_id not in valid:
                valid.append(scenario_id)
        else:
            invalid.append(raw)
    return valid, invalid


def _normalize_polygon(poly):
    """把单个多边形归一化成扁平 8 值列表，非法返回 None"""
    if not isinstance(poly, (list, tuple)) or not poly:
        return None

    # [[x1,y1],[x2,y2],...]
    if all(isinstance(p, (list, tuple)) for p in poly):
        if len(poly) != 4:
            return None
        flat = []
        for p in poly:
            if len(p) < 2:
                return None
            flat.extend([p[0], p[1]])
        poly = flat

    if len(poly) != 8:
        return None

    try:
        return [float(v) for v in poly]
    except (TypeError, ValueError):
        return None


def normalize_pol_points(pol_points):
    """
    polPoints 归一化为 detect_areas 格式

    Returns:
        [[x1,y1,x2,y2,x3,y3,x4,y4], ...]；空或非法返回 []
    """
    if pol_points is None or not isinstance(pol_points, (list, tuple)) or not pol_points:
        return []

    # 单个扁平多边形：[x1,y1,...,x4,y4]
    if all(not isinstance(p, (list, tuple)) for p in pol_points):
        poly = _normalize_polygon(pol_points)
        return [poly] if poly else []

    areas = []
    for item in pol_points:
        poly = _normalize_polygon(item)
        if poly:
            areas.append(poly)
    return areas


def image_unsupported_ids(algorithm_code, scenario_ids):
    """
    过滤单图模式不支持的场景

    Returns:
        (支持的场景 ID 列表, 不支持的场景 ID 列表)
    """
    engine = algorithm_to_engine(algorithm_code)
    if engine != ENGINE_BEHAVIOR:
        return list(scenario_ids), []
    supported = [sid for sid in scenario_ids if sid not in IMAGE_UNSUPPORTED_SCENARIO_IDS]
    unsupported = [sid for sid in scenario_ids if sid in IMAGE_UNSUPPORTED_SCENARIO_IDS]
    return supported, unsupported


def image_unsupported_object_ids(algorithm_code, object_class_ids):
    """单图模式下不受支持的原始 objectClassId 列表（用于错误提示）"""
    try:
        mapping = _OBJECT_TO_SCENARIO.get(int(algorithm_code), {})
    except (TypeError, ValueError):
        return []

    if object_class_ids is None:
        return []
    if not isinstance(object_class_ids, (list, tuple)):
        object_class_ids = [object_class_ids]

    bad = []
    for raw in object_class_ids:
        try:
            scenario_id = mapping.get(int(raw))
        except (TypeError, ValueError):
            continue
        if scenario_id in IMAGE_UNSUPPORTED_SCENARIO_IDS:
            bad.append(raw)
    return bad


def split_behavior_ids(scenario_ids):
    """行为场景 ID 拆分为 (yolo_ids, videomae_ids)"""
    yolo_ids = [sid for sid in scenario_ids if sid not in BEHAVIOR_VIDEOMAE_IDS]
    videomae_ids = [sid for sid in scenario_ids if sid in BEHAVIOR_VIDEOMAE_IDS]
    return yolo_ids, videomae_ids


def pick_alarm_code(engine, scenario_counts):
    """
    从场景计数中挑一个告警码

    Args:
        engine: ENGINE_* 之一
        scenario_counts: {内部场景 ID: 计数}

    Returns:
        int 告警码；无命中返回 None（调用方据此不推送）
    """
    code_map = _ENGINE_ALARM_CODE.get(engine, {})
    if not code_map or not scenario_counts:
        return None

    def _hit(scenario_id):
        try:
            return int(scenario_counts.get(scenario_id, 0)) > 0
        except (TypeError, ValueError):
            return False

    if engine == ENGINE_BEHAVIOR:
        for code in ALARM_CODE_PRIORITY:
            for scenario_id, mapped in code_map.items():
                if mapped == code and _hit(scenario_id):
                    return code
        return None

    for scenario_id in sorted(code_map.keys()):
        if _hit(scenario_id):
            return code_map[scenario_id]
    return None


# Spec §5.8 默认值（缺键时使用）
_ENGINE_DEFAULTS = {
    "skip_frame": 3,
    "alarm_cooldown": 5.0,
    "window_size": 20,
    "alarm_rate_thr": 0.1,
}


def build_engine_kwargs(engine, config_snapshot):
    """
    组装引擎可调参数

    behavior 返回四参数，chlor/water 只返回前两项。
    """
    snapshot = config_snapshot or {}

    skip_frame = snapshot.get("infermodel_skip_frame", _ENGINE_DEFAULTS["skip_frame"])
    alarm_cooldown = snapshot.get("alarm_tiem_interval", _ENGINE_DEFAULTS["alarm_cooldown"])

    try:
        skip_frame = int(skip_frame)
    except (TypeError, ValueError):
        skip_frame = _ENGINE_DEFAULTS["skip_frame"]
    try:
        alarm_cooldown = float(alarm_cooldown)
    except (TypeError, ValueError):
        alarm_cooldown = _ENGINE_DEFAULTS["alarm_cooldown"]

    kwargs = {
        "skip_frame": skip_frame,
        "alarm_cooldown": alarm_cooldown,
    }

    if engine == ENGINE_BEHAVIOR:
        window_size = snapshot.get("threshold_alarm_framenumber", _ENGINE_DEFAULTS["window_size"])
        alarm_rate_thr = snapshot.get("threshold_alarm_rate", _ENGINE_DEFAULTS["alarm_rate_thr"])
        try:
            window_size = int(window_size)
        except (TypeError, ValueError):
            window_size = _ENGINE_DEFAULTS["window_size"]
        try:
            alarm_rate_thr = float(alarm_rate_thr)
        except (TypeError, ValueError):
            alarm_rate_thr = _ENGINE_DEFAULTS["alarm_rate_thr"]
        kwargs["window_size"] = window_size
        kwargs["alarm_rate_thr"] = alarm_rate_thr

    return kwargs

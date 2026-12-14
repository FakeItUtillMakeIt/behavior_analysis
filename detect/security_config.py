"""
安全接口运行配置

仅作用于 /AI/video/security/* 新接口的任务，旧接口仍读 config/behvior_config.json 等。
"""
from __future__ import annotations

import copy
import json
import os
import tempfile

from logger import inner_logger

# Spec §5.8 默认值
DEFAULT_CONFIG = {
    "alarm_tiem_interval": 5,        # 告警冷却（秒）
    "infermodel_skip_frame": 3,      # 推理跳帧
    "pull_skip_frame": 0,            # 拉流跳帧（当前只回显）
    "pipeConcurrency": 16,           # 最大并发任务数（按 id）
    "threshold_alarm_framenumber": 20,  # 时序告警帧窗口
    "threshold_alarm_rate": 0.1,     # 告警率阈值
    "is_debug_mode": False,          # 调试日志
    "pushFrameW": 1920,              # 标注图宽
    "pushFrameH": 1080,              # 标注图高
    "area_threshold": 10000,         # 最小框面积（当前只回显）
    "is_area_filtering": True,       # 区域过滤开关（当前只回显）
}

_BOOL_KEYS = ("is_debug_mode", "is_area_filtering")

# (最小值, 最大值)，None 表示该侧不限制
_NUMBER_RANGES = {
    "alarm_tiem_interval": (0, None),
    "infermodel_skip_frame": (1, None),
    "pull_skip_frame": (0, None),
    "pipeConcurrency": (1, 256),
    "threshold_alarm_framenumber": (1, None),
    "threshold_alarm_rate": (0.0, 1.0),
    "pushFrameW": (1, None),
    "pushFrameH": (1, None),
    "area_threshold": (0, None),
}


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_config_path():
    return os.path.join(_project_root(), "config", "security_config.json")


class SecurityConfig:
    """运行配置：内存快照 + 原子落盘"""

    def __init__(self, path=None):
        self.path = path or default_config_path()
        self._data = dict(DEFAULT_CONFIG)
        self._load()

    def _load(self):
        """从磁盘加载，缺失或损坏时退回默认值"""
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                stored = json.load(f)
        except Exception as e:
            inner_logger.warning(f"安全接口配置读取失败，使用默认值: {e}")
            return
        if not isinstance(stored, dict):
            inner_logger.warning("安全接口配置格式异常，使用默认值")
            return
        for key, value in stored.items():
            if key not in DEFAULT_CONFIG:
                continue
            # 复用校验逻辑，非法值回退默认值，避免手改配置把服务卡死
            try:
                ok, reason = self._validate({key: value})
            except Exception as e:
                ok, reason = False, str(e)
            if ok:
                self._data[key] = value
            else:
                inner_logger.warning(f"安全接口配置项 {key} 非法（{reason}），回退默认值 {DEFAULT_CONFIG[key]}")

    def _validate(self, patch):
        """校验补丁，返回 (是否合法, 中文原因)"""
        for key, value in patch.items():
            if key not in DEFAULT_CONFIG:
                return False, f"未知配置项: {key}"

            if key in _BOOL_KEYS:
                if not isinstance(value, bool):
                    return False, f"配置项 {key} 必须是布尔值"
                continue

            if key not in _NUMBER_RANGES:
                return False, f"配置项 {key} 类型不支持"

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False, f"配置项 {key} 必须是数值"

            low, high = _NUMBER_RANGES[key]
            if low is not None and value < low:
                return False, f"配置项 {key} 不能小于 {low}"
            if high is not None and value > high:
                return False, f"配置项 {key} 不能大于 {high}"
        return True, ""

    def _persist(self):
        """原子写盘"""
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=directory,
                prefix=".security_config_", suffix=".tmp", delete=False
            ) as tmp:
                json.dump(self._data, tmp, ensure_ascii=False, indent=2)
                tmp_path = tmp.name
            os.replace(tmp_path, self.path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def snapshot(self):
        """返回深拷贝"""
        return copy.deepcopy(self._data)

    def get(self, key, default=None):
        return self._data.get(key, default)

    def update(self, patch):
        """
        更新配置

        Returns:
            (是否成功, 中文原因)；失败时不改内存、不落盘
        """
        if not isinstance(patch, dict) or not patch:
            return False, "配置补丁不能为空"

        ok, reason = self._validate(patch)
        if not ok:
            return False, reason

        new_data = dict(self._data)
        new_data.update(patch)

        old_data = self._data
        self._data = new_data
        try:
            self._persist()
        except Exception as e:
            self._data = old_data
            inner_logger.error(f"安全接口配置写入失败: {e}")
            return False, f"配置写入失败: {e}"
        return True, ""


_security_config = None


def get_security_config():
    """模块级单例"""
    global _security_config
    if _security_config is None:
        _security_config = SecurityConfig()
    return _security_config

"""
按 id 管理的视频分析任务注册表

- 一个 id 只对应一个算法任务
- runner / preflight / clock 均可注入，便于测试
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

from logger import inner_logger

# fps 统计窗口（秒）
FPS_WINDOW_SECONDS = 5.0


@dataclass
class TaskSpec:
    """任务描述（由 security_api 根据 addUrl 入参构建）"""
    task_id: str
    stream_url: str
    algorithm_code: int
    scenario_ids: list = field(default_factory=list)
    detect_areas: list = field(default_factory=list)
    pol_points: list = field(default_factory=list)
    do_push_stream: bool = False
    push_stream_url: str = ""
    is_hw_stream: bool = False
    common_param: dict = field(default_factory=dict)
    callback_url: str = ""
    image: str = ""


class _Task:
    """运行中的任务状态"""

    def __init__(self, spec, start_ts):
        self.spec = spec
        self.stop_event = threading.Event()
        self.thread = None
        self.start_ts = start_ts
        self.frame_times = deque()
        self.state = 1
        self.msg = "正在运行"


class TaskManager:
    """任务注册表：add / stop / query"""

    def __init__(self, runner, preflight=None, max_concurrency=16, clock=time.time, alarm_handler=None):
        """
        Args:
            runner: runner(spec, stop_event, on_alarm, on_frame)，阻塞直到 stop_event 置位
            preflight: preflight(spec) -> (ok, 中文原因)，默认恒真
            max_concurrency: 最大并发任务数（按 id）
            clock: 时间源，默认 time.time
            alarm_handler: alarm_handler(spec, alarm)，任务告警出口
        """
        self._runner = runner
        self._preflight = preflight or (lambda spec: (True, ""))
        # 允许传入可调用对象，实现并发上限热生效
        self._max_concurrency = max_concurrency
        self._clock = clock
        self._alarm_handler = alarm_handler
        self._tasks = {}
        self._lock = threading.Lock()

    # ---------- 内部 ----------

    def _limit(self):
        """当前并发上限（支持 callable，热生效）"""
        raw = self._max_concurrency
        if callable(raw):
            try:
                raw = raw()
            except Exception as e:
                inner_logger.error(f"读取并发上限失败，回退 16: {e}")
                raw = 16
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            return 16

    def _on_frame(self, task):
        """记录一帧处理时间，用于 fps 统计"""
        now = self._clock()
        with self._lock:
            task.frame_times.append(now)
            deadline = now - FPS_WINDOW_SECONDS
            while task.frame_times and task.frame_times[0] < deadline:
                task.frame_times.popleft()

    def _run(self, task):
        """任务线程主体"""
        spec = task.spec
        try:
            self._runner(
                spec,
                task.stop_event,
                lambda alarm: self._on_alarm(task, alarm),
                lambda: self._on_frame(task),
            )
        except Exception as e:
            inner_logger.error(f"任务 {spec.task_id} 运行异常: {e}")
            task.state = 0
            task.msg = f"运行异常: {e}"
        finally:
            # 无论正常结束还是异常，都置位停止信号，确保引擎子线程退出
            task.stop_event.set()
            with self._lock:
                if self._tasks.get(spec.task_id) is task:
                    if task.state == 1:
                        # 流结束等自然退出
                        task.state = 0
                        task.msg = "已结束"
                    self._tasks.pop(spec.task_id, None)
                inner_logger.info(f"任务 {spec.task_id} 已退出，剩余任务数: {len(self._tasks)}")

    def _on_alarm(self, task, alarm):
        """告警回调：转交注入的 alarm_handler（任务停止后不再投递）"""
        if self._alarm_handler is None or task.stop_event.is_set():
            return
        try:
            self._alarm_handler(task.spec, alarm)
        except Exception as e:
            inner_logger.error(f"任务 {task.spec.task_id} 告警处理异常: {e}")

    def _fps(self, task):
        with self._lock:
            return round(len(task.frame_times) / FPS_WINDOW_SECONDS, 2)

    # ---------- 对外 ----------

    def add(self, spec):
        """
        注册并启动任务

        Returns:
            (是否成功, 中文说明)
        """
        with self._lock:
            if spec.task_id in self._tasks:
                return False, "id已存在"
            if len(self._tasks) >= self._limit():
                return False, "并发已达上限"

        ok, reason = self._preflight(spec)
        if not ok:
            return False, reason or "任务启动失败"

        task = _Task(spec, self._clock())
        with self._lock:
            # 预检期间可能被其他线程抢先占用
            if spec.task_id in self._tasks:
                return False, "id已存在"
            if len(self._tasks) >= self._limit():
                return False, "并发已达上限"
            self._tasks[spec.task_id] = task

        thread = threading.Thread(
            target=self._run, args=(task,),
            name=f"Task-{spec.task_id}", daemon=True
        )
        task.thread = thread
        try:
            thread.start()
        except Exception as e:
            with self._lock:
                if self._tasks.get(spec.task_id) is task:
                    self._tasks.pop(spec.task_id, None)
            inner_logger.error(f"任务 {spec.task_id} 线程启动失败: {e}")
            return False, f"任务启动失败: {e}"
        inner_logger.info(f"任务已启动: id={spec.task_id}, algorithmCode={spec.algorithm_code}, url={spec.stream_url}")
        return True, "任务已启动"

    def stop(self, task_id, timeout=5.0):
        """
        停止任务

        Returns:
            (是否成功, 中文说明)
        """
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            return False, f"未找到任务: {task_id}"

        task.stop_event.set()
        if task.thread is not None:
            task.thread.join(timeout)
            if task.thread.is_alive():
                inner_logger.warning(f"任务 {task_id} 在 {timeout}s 内未退出，强制移除")

        with self._lock:
            task.state = 0
            task.msg = "已停止"
            self._tasks.pop(task_id, None)
        inner_logger.info(f"任务已停止: id={task_id}")
        return True, "已停止"

    def query(self):
        """查询在运行的任务"""
        with self._lock:
            tasks = list(self._tasks.values())

        now = self._clock()
        rows = []
        for task in tasks:
            spec = task.spec
            rows.append({
                "id": spec.task_id,
                "streamUrl": spec.stream_url,
                "algorithmCode": [spec.algorithm_code],
                "isPushStream": spec.do_push_stream,
                "pushStreamUrl": spec.push_stream_url,
                "recognitionRegion": spec.pol_points,
                "liveMilliseconds": int((now - task.start_ts) * 1000),
                "fps": self._fps(task),
                "msg": task.msg,
                "startTimestamp": int(task.start_ts),
                "state": task.state,
            })
        return rows

    def active_count(self):
        with self._lock:
            return len(self._tasks)

    def shutdown_all(self):
        """停止所有任务（测试与进程退出用）"""
        with self._lock:
            task_ids = list(self._tasks.keys())
        for task_id in task_ids:
            self.stop(task_id)

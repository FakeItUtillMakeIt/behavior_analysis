# 安全视频分析接口适配 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在保留旧 `/AI/realtime_analysis/v1/*` 的前提下，新增 `/AI/video/security/*` 六个接口，按 `id` 管理任务、按 `algorithmCode` 分派行为/氯碱/水迹水汽三个引擎，并回调 `oriImg/resultImg/statusCode(告警码)`。

**Architecture:** 薄适配层：`security_api.py`（路由）+ `task_manager.py`（按 id 的任务注册表，引擎以可注入 runner 形式接入）+ `alarm_mapping.py`（纯映射/归一化）+ `security_config.py`（运行配置持久化）+ 新增 `detect_water.py`/`scenarios_water.py`（克隆 chlor 结构）。引擎只做两处小改：回调补 `ori_img`，新增可选参数 `skip_frame/alarm_cooldown/window_size/alarm_rate_thr`。

**Tech Stack:** Python 3.8 兼容（`from __future__ import annotations`，禁用 `X | Y` 注解与 `match`）、Flask、pytest、OpenCV、ultralytics。

**Spec:** `docs/superpowers/specs/2026-12-14-security-api-adapt-design.md`

## Global Constraints

- 旧路由 `/AI/realtime_analysis/v1/{detect, detect_stream, stop, scenarios}` 的请求/响应必须零变化。
- 新接口外层 `statusCode`：`1` 正常、`0` 异常；回调里的 `statusCode` 是告警码，两者不得混用。
- 一个 `id` 只对应一个算法任务；重复 `id` → `success=false, "id已存在"`。
- `addUrl` 同步探测流，最长 3 秒；失败必须回滚注册、不留线程。
- `stopUrl` 先置 `stop_event` 再有限超时 join（5 秒）。
- `pipeConcurrency` 按 `id`（任务）计数，默认 16。
- 告警码：行为 103/40/39/41/42/45/52/101/102/104/105（打架 11 无码不推），氯碱 57/54/55/56，水迹水汽 180/181。
- `run_scenario_checks` 等既有函数签名不得破坏；新增参数一律尾部带默认值 `None`。
- 不引入新运行时依赖（pytest 仅开发期）。
- 不实现推流；`doPushStream`/`pushStreamUrl`/`isHwStream` 只接收、回显、记录。
- 代码注释、日志、校验文案用中文，与现有文件风格一致（中文 docstring + `inner_logger/outter_logger`）。

## 文件结构

| 文件 | 责任 |
|---|---|
| `detect/alarm_mapping.py` | 纯函数：算法→引擎、objectClassId↔内部场景 ID、场景 ID→告警码、告警码优先级、polPoints 归一化、行为 ID 拆分、引擎 kwargs 组装 |
| `detect/security_config.py` | `SecurityConfig`：默认值、校验、原子写 `config/security_config.json` |
| `detect/scenarios_water.py` | 水迹/水汽判定（阈值 0.5）、`WATER_ALARM_NAMES`、`run_water_scenario_checks`、`get_water_alarm_summary` |
| `detect/detect_water.py` | `detect_video_water_stream`，克隆 chlor 循环；回调带 `image_base64`/`ori_img`/`frame_obj` |
| `detect/drawing_utils.py` | 追加 `add_water_stats_panel`、`draw_water_alarm_frame`（复用 `draw_result`） |
| `detect/task_manager.py` | `TaskSpec`、`TaskManager`（add/stop/query/fps 统计/并发上限），runner/preflight/clock 可注入 |
| `detect/security_api.py` | Blueprint：6 路由、入参校验、回调 payload 组装、真实 runner 与 preflight |
| `detect/app.py` | 只加 `register_blueprint` 一行 |
| `config/water_config.json` | `{"water_model": "./models/yolo/water_steam.pt"}` |
| `config/security_config.json` | 默认运行配置（见 Spec §5.8） |
| `tests/*` | pytest 单测（不加载模型、不连真流） |

## Review Focus

1. `addUrl` 收到非数组、空数组、单对象 → 返回 `statusCode:0`，绝不 500。
2. `polPoints` 畸形（`None`、`[]`、`[[]]`、单个扁平多边形、多层嵌套）→ 归一化后全域或正确区域，不抛异常。
3. `objectClassId` 含未知值 → 该项 `success=false`，同批其他项照常启动。
4. 同 `id` 重复、超并发、流打不开 → `success=false`，注册表无残留、无悬挂线程。
5. 回调字段恒齐全：`commonParam`（上游传 `None` 时补 `{}`）、`id`、`oriImg`、`resultImg`、`statusCode`、`timestamp`。
6. 停止后 `queryUrl` 不再列出该 `id`，线程已退出；旧接口回归不变。

---

### Task 1: 告警映射与归一化

**Files:**
- Create: `detect/alarm_mapping.py`
- Create: `tests/conftest.py`
- Test: `tests/test_alarm_mapping.py`

**Interfaces:**
- Produces:
  - `ALGORITHM_BEHAVIOR = 0`, `ALGORITHM_CHLOR = 5`, `ALGORITHM_WATER = 6`, `ALGORITHM_RELATION = 7`
  - `ENGINE_BEHAVIOR = "behavior"`, `ENGINE_CHLOR = "chlor"`, `ENGINE_WATER = "water"`
  - `algorithm_to_engine(algorithm_code: int) -> str | None`
  - `BEHAVIOR_OBJECT_TO_SCENARIO: dict[int, int]`（0→0,1→7,2→1,3→2,4→8,5→9,6→10,9→3,10→4,13→5,14→6）
  - `SCENARIO_TO_ALARM_CODE: dict[int, int]`（0→103,1→40,2→39,3→41,4→42,5→45,6→52,7→101,8→102,9→104,10→105）
  - `CHLOR_ALARM_CODE: dict[int, int]`（0→57,1→54,2→55,3→56）
  - `WATER_ALARM_CODE: dict[int, int]`（0→180,1→181）
  - `ALARM_CODE_PRIORITY: list[int]`（[103,40,39,41,42,45,52,101,102,104,105]）
  - `translate_object_class_ids(algorithm_code: int, object_class_ids) -> tuple[list[int], list[str]]`（返回有效内部场景 ID、无效原始值列表）
  - `normalize_pol_points(pol_points) -> list[list[float]]`（输出 `[[x1,y1,x2,y2,x3,y3,x4,y4], ...]`，空/非法 → `[]`）
  - `split_behavior_ids(scenario_ids: list[int]) -> tuple[list[int], list[int]]`（yolo_ids, videomae_ids）
  - `pick_alarm_code(engine: str, scenario_counts: dict[int, int]) -> int | None`
  - `build_engine_kwargs(engine: str, config_snapshot: dict) -> dict`（behavior 返回 `{"skip_frame": int, "alarm_cooldown": float, "window_size": int, "alarm_rate_thr": float}`；chlor/water 只含前两项；缺键用 Spec §5.8 默认）

- [ ] **Step 1: 写失败测试** `tests/test_alarm_mapping.py`

```python
from __future__ import annotations
import pytest
from alarm_mapping import (
    ALGORITHM_BEHAVIOR, ALGORITHM_CHLOR, ALGORITHM_WATER, ALGORITHM_RELATION,
    ENGINE_BEHAVIOR, ENGINE_CHLOR, ENGINE_WATER,
    algorithm_to_engine, translate_object_class_ids, normalize_pol_points,
    split_behavior_ids, pick_alarm_code,
)


def test_algorithm_to_engine():
    assert algorithm_to_engine(0) == ENGINE_BEHAVIOR
    assert algorithm_to_engine(5) == ENGINE_CHLOR
    assert algorithm_to_engine(6) == ENGINE_WATER
    assert algorithm_to_engine(7) is None
    assert algorithm_to_engine(99) is None


def test_translate_behavior_object_class_ids():
    ids, invalid = translate_object_class_ids(ALGORITHM_BEHAVIOR, [0, 1, 2, 3, 6])
    assert ids == [0, 7, 1, 2, 10]
    assert invalid == []


def test_translate_unknown_object_class_id():
    ids, invalid = translate_object_class_ids(ALGORITHM_BEHAVIOR, [0, 77])
    assert ids == [0]
    assert invalid == [77]


def test_translate_empty_means_all():
    ids, invalid = translate_object_class_ids(ALGORITHM_CHLOR, [])
    assert ids == [0, 1, 2, 3]
    assert invalid == []


def test_normalize_pol_points_forms():
    assert normalize_pol_points(None) == []
    assert normalize_pol_points([]) == []
    assert normalize_pol_points([[]]) == []
    assert normalize_pol_points([0, 0, 10, 0, 10, 10, 0, 10]) == [[0, 0, 10, 0, 10, 10, 0, 10]]
    assert normalize_pol_points([[0, 0, 10, 0, 10, 10, 0, 10]]) == [[0, 0, 10, 0, 10, 10, 0, 10]]
    assert normalize_pol_points([[[0, 0], [10, 0], [10, 10], [0, 10]]]) == [[0, 0, 10, 0, 10, 10, 0, 10]]
    assert normalize_pol_points([[1, 2, 3]]) == []


def test_split_behavior_ids():
    assert split_behavior_ids([0, 7, 10]) == ([0, 7], [10])
    assert split_behavior_ids([11]) == ([], [11])


def test_pick_alarm_code_priority():
    assert pick_alarm_code(ENGINE_BEHAVIOR, {8: 1, 0: 1}) == 103
    assert pick_alarm_code(ENGINE_BEHAVIOR, {9: 1}) == 104
    assert pick_alarm_code(ENGINE_BEHAVIOR, {11: 1}) is None
    assert pick_alarm_code(ENGINE_BEHAVIOR, {}) is None
    assert pick_alarm_code(ENGINE_CHLOR, {2: 1}) == 55
    assert pick_alarm_code(ENGINE_WATER, {1: 2}) == 181
```

- [ ] **Step 2: 运行确认失败** — 首次先 `pip install pytest`（仅开发环境）；`python -m pytest tests/test_alarm_mapping.py -v`，期望 `ModuleNotFoundError`。测试需在 `detect/` 与项目根同时可导入：计划统一在项目根执行，`tests/conftest.py` 里 `sys.path.insert(0, "detect")`（Task 1 一并创建）。

- [ ] **Step 3: 实现 `detect/alarm_mapping.py`**
顶部 `from __future__ import annotations`。映射表按 §5.3/§5.4 原值写死，并加 `# 见 adapt.md 告警码` 注释。`normalize_pol_points` 规则：`None`/非 list → `[]`；元素若是 4 点列表（`[[x,y],...]`）则摊平；若长度 == 8 且全为数值则保留；其余丢弃。`split_behavior_ids`：内部 ID 10/11 归 videomae，其余归 yolo。`pick_alarm_code`：behavior 按 `ALARM_CODE_PRIORITY` 顺序取首个 `scenario_counts` 中计数 > 0 的 ID 对应码；chlor/water 按各自字典，未命中返回 `None`。`build_engine_kwargs` 返回行为四参数（chlor/water 两参数），值来自传入快照，缺键用 Spec §5.8 默认。另建 `tests/conftest.py`：

```python
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detect"))
```

- [ ] **Step 4: 运行通过** — 同上命令，期望 7 passed。

- [ ] **Step 5: 提交**
```bash
git add detect/alarm_mapping.py tests/test_alarm_mapping.py
git commit -m "feat: 新增告警码与类别映射模块"
```

---

### Task 2: 运行配置存储

**Files:**
- Create: `detect/security_config.py`
- Create: `config/security_config.json`
- Test: `tests/test_security_config.py`

**Interfaces:**
- Produces:
  - `DEFAULT_CONFIG: dict`（Spec §5.8 的 11 个键与默认值）
  - `class SecurityConfig:`
    - `__init__(self, path: str | None = None)`，默认 `config/security_config.json`（相对项目根）
    - `snapshot(self) -> dict`（深拷贝）
    - `get(self, key: str, default=None)`
    - `update(self, patch: dict) -> tuple[bool, str]`（全部合法才写入并原子落盘；未知键或非法值返回 `(False, 中文原因)`，不改内存）
  - `get_security_config() -> SecurityConfig`（模块级单例）

- [ ] **Step 1: 写失败测试**

```python
from __future__ import annotations
import json
from security_config import SecurityConfig


def test_defaults_when_file_missing(tmp_path):
    cfg = SecurityConfig(str(tmp_path / "none.json"))
    assert cfg.get("pipeConcurrency") == 16
    assert cfg.get("alarm_tiem_interval") == 5


def test_update_persists(tmp_path):
    p = tmp_path / "cfg.json"
    cfg = SecurityConfig(str(p))
    ok, msg = cfg.update({"alarm_tiem_interval": 10})
    assert ok, msg
    assert cfg.get("alarm_tiem_interval") == 10
    assert json.loads(p.read_text())["alarm_tiem_interval"] == 10


def test_update_rejects_unknown_key(tmp_path):
    cfg = SecurityConfig(str(tmp_path / "cfg.json"))
    ok, msg = cfg.update({"nope": 1})
    assert not ok and "nope" in msg
    assert "nope" not in cfg.snapshot()


def test_update_rejects_bad_value(tmp_path):
    cfg = SecurityConfig(str(tmp_path / "cfg.json"))
    assert cfg.update({"alarm_tiem_interval": -1})[0] is False
    assert cfg.update({"is_debug_mode": "yes"})[0] is False
    assert cfg.update({"threshold_alarm_rate": 2.0})[0] is False
```

- [ ] **Step 2: 运行确认失败** — `python -m pytest tests/test_security_config.py -v`.

- [ ] **Step 3: 实现** — 数值键做范围校验：`alarm_tiem_interval >= 0`、`infermodel_skip_frame >= 1`、`pull_skip_frame >= 0`、`pipeConcurrency 1..256`、`threshold_alarm_framenumber >= 1`、`threshold_alarm_rate 0..1`、`pushFrameW/H >= 1`、`area_threshold >= 0`；`is_debug_mode`/`is_area_filtering` 必须是 `bool`。写入用 `tempfile.NamedTemporaryFile(dir=同目录)` + `os.replace` 原子替换，`json.dump(..., ensure_ascii=False, indent=2)`。`config/security_config.json` 落盘内容即 `DEFAULT_CONFIG`。

- [ ] **Step 4: 运行通过** — 4 passed。

- [ ] **Step 5: 提交**
```bash
git add detect/security_config.py config/security_config.json tests/test_security_config.py
git commit -m "feat: 新增安全接口运行配置存储"
```

---

### Task 3: 水迹水汽引擎

**Files:**
- Create: `detect/scenarios_water.py`
- Create: `detect/detect_water.py`
- Modify: `detect/drawing_utils.py`（文件末尾追加两个函数）
- Create: `config/water_config.json`
- Test: `tests/test_scenarios_water.py`

**Interfaces:**
- Consumes: `draw_result`（已存在）、`logger`
- Produces:
  - `scenarios_water.WATER_ALARM_NAMES = {0: "水迹", 1: "水汽"}`
  - `WATER_SCENARIO_IDS = [0, 1]`
  - `run_water_scenario_checks(all_dets: list[list[float]], scenario_ids: list[int]) -> dict[int, int]`
  - `get_water_alarm_summary(results: dict[int, int]) -> dict[str, int]`
  - `drawing_utils.add_water_stats_panel(image, alarm_message: dict, logo_img=None, scenario_ids=None)`（PIL Image 进 PIL Image 出）
  - `drawing_utils.draw_water_alarm_frame(frame, detections, alarm_scenarios, alarm_counts, logo_path=None, scenario_ids=None) -> numpy.ndarray`（BGR 进 BGR 出）
  - `detect_water.load_config() -> dict`
  - `detect_water.detect_video_water_stream(video_path, water_model_path, scenario_ids, callback=None, detect_areas=None, stop_event=None, skip_frame=None, alarm_cooldown=None)`，回调 payload 与 chlor 同构并含 `ori_img`

- [ ] **Step 1: 写失败测试**（只测纯逻辑与绘图，不加载模型）

```python
from __future__ import annotations
import numpy as np
from scenarios_water import run_water_scenario_checks, get_water_alarm_summary
from drawing_utils import draw_water_alarm_frame


def test_water_trace_detected():
    dets = [[10, 10, 60, 60, 0.9, 0]]
    assert run_water_scenario_checks(dets, [0, 1]) == {0: 1, 1: 0}


def test_steam_below_threshold_ignored():
    dets = [[10, 10, 60, 60, 0.2, 1]]
    assert run_water_scenario_checks(dets, [1]) == {1: 0}


def test_summary_names():
    assert get_water_alarm_summary({0: 2, 1: 0}) == {"水迹": 2}


def test_draw_water_alarm_frame_shape():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = draw_water_alarm_frame(frame, [[10, 10, 60, 60, 0.9, 0]], {"水迹": 1}, {0: 1}, scenario_ids=[0, 1])
    assert out.shape == (240, 320, 3)
```

- [ ] **Step 2: 运行确认失败** — `python -m pytest tests/test_scenarios_water.py -v`.

- [ ] **Step 3: 实现**
  - `scenarios_water.py`：照 `scenarios_chlor.py` 结构，类别常量 `WATER_TRACE=0`、`STEAM=1`，阈值模块级 `_water_thresh/_steam_thresh = 0.5`，`load_scenario_config(config)` 允许覆盖。
  - `drawing_utils.py`：`add_water_stats_panel` 复制 `add_chlor_stats_panel` 的版式，标题用"水迹水汽"、条目 `水迹/水汽`，有告警红、无告警绿；`draw_water_alarm_frame` 内部 `draw_result` + `add_water_stats_panel`，最后 `cv2.cvtColor(...RGB2BGR)`，非 PIL 输入直接返回原帧。
  - `detect_water.py`：复制 `detect_chlor.py` 循环并改名；`skip_frame = 3 if skip_frame is None else skip_frame`，`alarm_cooldown = 5.0 if alarm_cooldown is None else alarm_cooldown`；告警回调增加 `'ori_img': 原帧base64`（在 `cv2.imencode` 标注帧之前先编码原帧），保留 `image_base64/frame_obj/detections/alarm_counts`。
  - `config/water_config.json`：`{"water_model": "./models/yolo/water_steam.pt"}`；`load_config` 解析相对路径为项目根下绝对路径（照 `detect_behavior.load_config` 写法）。

- [ ] **Step 4: 运行通过** — 4 passed；再跑 `python -c "import detect_water"`（在 `detect/` 目录）确认无语法/导入错误。

- [ ] **Step 5: 提交**
```bash
git add detect/scenarios_water.py detect/detect_water.py detect/drawing_utils.py config/water_config.json tests/test_scenarios_water.py
git commit -m "feat: 新增水迹水汽检测引擎"
```

---

### Task 4: 引擎回调补原始帧与可选参数

**Files:**
- Modify: `detect/detect_behavior.py`（`detect_video_yolo_stream`、`detect_video_combined_stream`、`alarm_monitor` 内 `alarm_callback` 调用、`save_alarm_image` 返回值）
- Modify: `detect/detect_chlor.py`（`detect_video_chlor_stream`）
- Test: `tests/test_engine_signatures.py`

**Interfaces:**
- Produces:
  - `detect_video_yolo_stream(video_path, yolo_model_path, scenario_ids, callback=None, detect_areas=None, stop_event=None, skip_frame=None, alarm_cooldown=None, window_size=None, alarm_rate_thr=None)`
  - `detect_video_combined_stream(video_path, yolo_model_path, yolo_scenario_ids, videomae_scenario_ids, callback=None, detect_areas=None, stop_event=None, alarm_callback=None, skip_frame=None, alarm_cooldown=None, window_size=None, alarm_rate_thr=None)`
  - `detect_video_chlor_stream(video_path, chlor_model_path, scenario_ids, callback=None, detect_areas=None, stop_event=None, skip_frame=None, alarm_cooldown=None)`
  - fused 告警回调 payload 增加键 `'ori_img': str`（base64 jpg，绘制前的原帧）和 `'alarm_counts': dict`（内部场景 ID→计数，已把 VideoMAE 的 climb/fight 折算成 10/11）
  - `save_alarm_image(...)` 返回值改为 `(img_path, saved, img_base64, ori_base64, merged_counts)`
  - chlor 回调 payload 增加键 `'ori_img': str`

- [ ] **Step 1: 写失败测试**

```python
from __future__ import annotations
import inspect
import detect_behavior
import detect_chlor

NEW_PARAMS = {"skip_frame", "alarm_cooldown"}


def test_combined_stream_accepts_overrides():
    sig = inspect.signature(detect_behavior.detect_video_combined_stream)
    for name in NEW_PARAMS | {"window_size", "alarm_rate_thr"}:
        assert name in sig.parameters
        assert sig.parameters[name].default is None


def test_chlor_stream_accepts_overrides():
    sig = inspect.signature(detect_chlor.detect_video_chlor_stream)
    for name in NEW_PARAMS:
        assert name in sig.parameters
        assert sig.parameters[name].default is None
```

- [ ] **Step 2: 运行确认失败** — `python -m pytest tests/test_engine_signatures.py -v`（`skip_frame` 未定义 → AssertionError）。

- [ ] **Step 3: 实现（behavior 侧）**
  - `detect_video_yolo_stream` / `detect_video_combined_stream` 尾部加参数，函数体内 `x = 默认值 if x is None else x`（`skip_frame=3`、`alarm_cooldown=5.0`、`window_size=20`、`alarm_rate_thr=0.5`），`combined` 把四个值透传。
  - `save_alarm_image(...)` 返回值改为 5 元组：在 `draw_alarm_frame` **之前** 用 `cv2.imencode` 编码 `frame_obj` 得 `ori_base64`（`frame_obj is None` 时 `None`），并返回内部已算好的 `merged_alarm_counts`。
  - `alarm_monitor` 里 `alarm_callback({... 'alarm_img': img_base64, 'ori_img': ori_base64, 'alarm_counts': merged_counts ...})`。

- [ ] **Step 4: 实现（chlor 侧）**
  - 尾部加 `skip_frame=None, alarm_cooldown=None` 并解析默认值（3 / 5.0）。
  - 告警分支先 `cv2.imencode('.jpg', frame)` 得 `ori_b64`，回调 payload 加 `'ori_img': ori_b64`（`alarm_counts` 已有）。
  - 旧路由行为不变：新增参数为 `None` 时数值与改动前完全一致（3/5.0/20/0.5）。

- [ ] **Step 5: 运行通过** — 2 passed；再 `python -c "import detect_behavior, detect_chlor"`（`detect/` 目录）。

- [ ] **Step 6: 提交**
```bash
git add detect/detect_behavior.py detect/detect_chlor.py tests/test_engine_signatures.py
git commit -m "feat: 引擎支持跳帧/冷却覆盖并回调原始帧"
```

---

### Task 5: 任务管理器

**Files:**
- Create: `detect/task_manager.py`
- Test: `tests/test_task_manager.py`

**Interfaces:**
- Produces:
  - `@dataclass class TaskSpec:` 字段 `task_id: str`、`stream_url: str`、`algorithm_code: int`、`scenario_ids: list`、`detect_areas: list`、`pol_points: list`、`do_push_stream: bool`、`push_stream_url: str`、`is_hw_stream: bool`、`common_param: dict`、`callback_url: str`
  - `class TaskManager:`
    - `__init__(self, runner, preflight=None, max_concurrency=16, clock=time.time)`；`runner(spec, stop_event, on_alarm, on_frame)` 由调用方注入；`preflight(spec) -> tuple[bool, str]` 默认恒真
    - `add(self, spec: TaskSpec) -> tuple[bool, str]`
    - `stop(self, task_id: str, timeout: float = 5.0) -> tuple[bool, str]`
    - `query(self) -> list[dict]`（每项含 `id/streamUrl/algorithmCode/objectClassId/isPushStream/pushStreamUrl/recognitionRegion/liveMilliseconds/fps/msg/startTimestamp/state`）
    - `active_count(self) -> int`
    - `shutdown_all(self)`（测试与进程退出用）

- [ ] **Step 1: 写失败测试**（假 runner，不碰真引擎）

```python
from __future__ import annotations
import threading
import time
from task_manager import TaskManager, TaskSpec


def make_spec(task_id="t1", algo=0):
    return TaskSpec(task_id=task_id, stream_url="rtsp://x", algorithm_code=algo,
                    scenario_ids=[0], detect_areas=[], pol_points=[], do_push_stream=False,
                    push_stream_url="", is_hw_stream=False, common_param={}, callback_url="")


def blocking_runner(spec, stop_event, on_alarm, on_frame):
    while not stop_event.is_set():
        on_frame()
        time.sleep(0.01)


def test_add_and_query():
    tm = TaskManager(runner=blocking_runner, max_concurrency=4)
    ok, msg = tm.add(make_spec())
    assert ok, msg
    rows = tm.query()
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == "t1" and row["state"] == 1
    assert row["algorithmCode"] == [0]
    assert row["msg"] == "正在运行"
    assert row["liveMilliseconds"] >= 0
    tm.shutdown_all()


def test_duplicate_id_rejected():
    tm = TaskManager(runner=blocking_runner, max_concurrency=4)
    assert tm.add(make_spec())[0] is True
    ok, msg = tm.add(make_spec())
    assert ok is False and "id已存在" in msg
    tm.shutdown_all()


def test_concurrency_limit():
    tm = TaskManager(runner=blocking_runner, max_concurrency=1)
    assert tm.add(make_spec("a"))[0] is True
    ok, msg = tm.add(make_spec("b"))
    assert ok is False and "并发" in msg
    tm.shutdown_all()


def test_preflight_failure_leaves_no_task():
    tm = TaskManager(runner=blocking_runner, preflight=lambda spec: (False, "视频流打开失败"), max_concurrency=4)
    ok, msg = tm.add(make_spec())
    assert ok is False and msg == "视频流打开失败"
    assert tm.query() == [] and tm.active_count() == 0


def test_stop_removes_task_and_thread_exits():
    tm = TaskManager(runner=blocking_runner, max_concurrency=4)
    tm.add(make_spec())
    thread = tm._tasks["t1"].thread
    ok, _ = tm.stop("t1")
    assert ok is True
    assert not thread.is_alive()
    assert tm.query() == []


def test_stop_unknown_id():
    tm = TaskManager(runner=blocking_runner, max_concurrency=4)
    ok, msg = tm.stop("nope")
    assert ok is False and "nope" in msg
```

- [ ] **Step 2: 运行确认失败** — `python -m pytest tests/test_task_manager.py -v`.

- [ ] **Step 3: 实现**
  - 内部 `_Task` 持有 `spec/stop_event/thread/start_ts/frame_times(deque)/state/msg`；`on_frame` 只追加 `clock()` 到 `frame_times`（保留 5 秒窗口，`popleft` 更早的）。
  - `add`：`id` 已在 `_tasks` → `(False, "id已存在")`；`len(_tasks) >= max_concurrency` → `(False, "并发已达上限")`；`preflight` 失败 → 原样返回其消息，不注册；否则注册、起 `threading.Thread(target=self._run, daemon=True)`，返回 `(True, "任务已启动")`。
  - `_run` 包 `try/except Exception`，异常记日志并把 `state=0, msg=异常信息`，最后 `_tasks.pop`。
  - `fps = len(frame_times) / 5.0`（保留两位小数）；`liveMilliseconds = int((clock() - start_ts) * 1000)`；`startTimestamp = int(start_ts)`；`recognitionRegion = spec.pol_points`；`objectClassId` 不返回（Spec 的 `queryUrl` 样例无此键）。
  - `stop`：不存在 → `(False, "未找到任务: {id}")`；否则 `stop_event.set()`、`thread.join(timeout)`、仍在跑则 `state=0` 后 `_tasks.pop`，返回 `(True, "已停止")`。
  - 线程安全：所有 `_tasks` 读写持 `threading.Lock()`。

- [ ] **Step 4: 运行通过** — 6 passed。

- [ ] **Step 5: 提交**
```bash
git add detect/task_manager.py tests/test_task_manager.py
git commit -m "feat: 新增按 id 的任务管理器"
```

---

### Task 6: 安全接口路由

**Files:**
- Create: `detect/security_api.py`
- Test: `tests/test_security_api.py`

**Interfaces:**
- Consumes: Task 1–5 全部公开接口；`detect_behavior.detect_video_combined_stream`、`detect_chlor.detect_video_chlor_stream`、`detect_water.detect_video_water_stream`
- Produces:
  - `security_bp = Blueprint("security", __name__, url_prefix="/AI/video/security")`
  - `build_task_spec(item: dict) -> tuple[TaskSpec | None, str]`（校验 + 归一化，失败返回 `(None, 中文原因)`）
  - `build_callback_payload(task, alarm: dict, engine: str) -> dict | None`（告警码为 `None` 时返回 `None` 表示不推送）
  - `create_task_manager(config=None) -> TaskManager`（注入真实 runner/preflight）
  - 路由：`POST /addUrl`、`POST /stopUrl`、`GET|POST /heart`、`GET|POST /queryUrl`、`GET /queryConfig`、`POST /modifyConfig`

- [ ] **Step 1: 写失败测试**（Flask test client + 假 manager）

```python
from __future__ import annotations
import pytest
from flask import Flask
import security_api


class FakeManager:
    def __init__(self):
        self.added = []
        self.stopped = []

    def add(self, spec):
        if spec.task_id == "dup":
            return False, "id已存在"
        self.added.append(spec)
        return True, "任务已启动"

    def stop(self, task_id, timeout=5.0):
        if task_id == "missing":
            return False, "未找到任务: missing"
        self.stopped.append(task_id)
        return True, "已停止"

    def query(self):
        return [{"id": "t1", "state": 1, "msg": "正在运行"}]


class FakeConfig:
    def __init__(self):
        self.data = {"alarm_tiem_interval": 5, "pipeConcurrency": 16}

    def snapshot(self):
        return dict(self.data)

    def update(self, patch):
        if "bad" in patch:
            return False, "未知配置项: bad"
        self.data.update(patch)
        return True, "ok"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(security_api, "_manager", FakeManager())
    monkeypatch.setattr(security_api, "_config", FakeConfig())
    app = Flask(__name__)
    app.register_blueprint(security_api.security_bp)
    return app.test_client()


def test_add_url_success(client):
    r = client.post("/AI/video/security/addUrl", json=[{
        "id": "t1", "streamUrl": "rtsp://x", "algorithmCode": 0,
        "polPoints": [], "objectClassId": [0], "callBackUrl": "http://cb",
    }])
    body = r.get_json()
    assert r.status_code == 200
    assert body["statusCode"] == 1
    assert body["resultData"][0] == {"id": "t1", "idMessage": "任务已启动", "success": True}


def test_add_url_rejects_non_list(client):
    body = client.post("/AI/video/security/addUrl", json={"id": "x"}).get_json()
    assert body["statusCode"] == 0


def test_add_url_partial_failure(client):
    body = client.post("/AI/video/security/addUrl", json=[
        {"id": "t1", "streamUrl": "rtsp://x", "algorithmCode": 0},
        {"id": "dup", "streamUrl": "rtsp://y", "algorithmCode": 0},
    ]).get_json()
    assert body["statusCode"] == 1
    assert body["resultData"][1]["success"] is False
    assert body["resultData"][1]["idMessage"] == "id已存在"


def test_add_url_unsupported_algorithm(client):
    body = client.post("/AI/video/security/addUrl", json=[
        {"id": "r1", "streamUrl": "rtsp://x", "algorithmCode": 7},
    ]).get_json()
    assert body["resultData"][0]["success"] is False
    assert "不支持" in body["resultData"][0]["idMessage"]


def test_stop_url(client):
    body = client.post("/AI/video/security/stopUrl", json=[{"id": "t1"}]).get_json()
    assert body["statusCode"] == 1 and body["resultData"][0]["success"] is True
    body = client.post("/AI/video/security/stopUrl", json=[{"id": "missing"}]).get_json()
    assert body["resultData"][0]["success"] is False


def test_heart(client):
    for method in (client.get, client.post):
        body = method("/AI/video/security/heart").get_json()
        assert body["statusCode"] == 1 and body["message"] == "请求成功"


def test_query_url(client):
    body = client.get("/AI/video/security/queryUrl").get_json()
    assert body["statusCode"] == 1
    assert body["resultData"][0]["id"] == "t1"


def test_query_config(client):
    body = client.get("/AI/video/security/queryConfig").get_json()
    assert body["statusCode"] == 1
    assert body["resultData"]["alarm_tiem_interval"] == 5


def test_modify_config(client):
    assert client.post("/AI/video/security/modifyConfig", json={"alarm_tiem_interval": 9}).get_json()["statusCode"] == 1
    assert client.post("/AI/video/security/modifyConfig", json={"bad": 1}).get_json()["statusCode"] == 0


def test_add_url_unknown_object_class(client):
    body = client.post("/AI/video/security/addUrl", json=[
        {"id": "o1", "streamUrl": "rtsp://x", "algorithmCode": 0, "objectClassId": [0, 77]},
        {"id": "o2", "streamUrl": "rtsp://y", "algorithmCode": 0, "objectClassId": [0]},
    ]).get_json()
    assert body["resultData"][0]["success"] is False
    assert "77" in body["resultData"][0]["idMessage"]
    assert body["resultData"][1]["success"] is True


def test_build_callback_payload_fields():
    spec = type("S", (), {"task_id": "t1", "common_param": None, "callback_url": "http://cb"})()
    alarm = {"alarm_counts": {0: 1}, "ori_img": "AAA", "alarm_img": "BBB"}
    payload = security_api.build_callback_payload(spec, alarm, "behavior")
    assert payload["commonParam"] == {}
    assert payload["id"] == "t1"
    assert payload["oriImg"] == "AAA"
    assert payload["resultImg"] == "BBB"
    assert payload["statusCode"] == 103
    assert isinstance(payload["timestamp"], int)


def test_build_callback_payload_fight_not_pushed():
    spec = type("S", (), {"task_id": "t1", "common_param": {}, "callback_url": "http://cb"})()
    assert security_api.build_callback_payload(spec, {"alarm_counts": {11: 1}}, "behavior") is None


def _jpg_b64(w, h):
    import base64
    import cv2
    import numpy as np
    ok, buf = cv2.imencode(".jpg", np.zeros((h, w, 3), dtype=np.uint8))
    return base64.b64encode(buf).decode()


def test_resize_image_b64():
    import base64
    import cv2
    import numpy as np
    out = security_api.resize_image_b64(_jpg_b64(32, 24), 16, 12)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(out), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (12, 16)


def test_apply_debug_mode(monkeypatch):
    import logger
    monkeypatch.setattr(logger.inner_logger, "setLevel", lambda lvl: setattr(logger.inner_logger, "level", lvl))
    security_api.apply_debug_mode({"is_debug_mode": True})
    assert logger.inner_logger.level == logger.logging.DEBUG
```

- [ ] **Step 2: 运行确认失败** — `python -m pytest tests/test_security_api.py -v`.

- [ ] **Step 3: 实现（纯函数层）**
  - 模块级 `_manager = None`、`_config = None`，`get_manager()`/`get_config()` 惰性初始化（真实场景 `create_task_manager()` + `get_security_config()`），测试通过 `monkeypatch` 直接替换。
  - `build_task_spec`：`id` 必填非空、`streamUrl` 必填、`algorithmCode` 必须在 `{0,5,6}`（7 或其它 → "算法不支持"）；`objectClassId` 经 `translate_object_class_ids` 转换，`invalid` 非空 → 拒绝并给出"objectClassId 不支持: {...}"；`polPoints` 经 `normalize_pol_points`；`callback_url` 非空时校验 `http(s)://`；`commonParam` 非 dict → 补 `{}`。
  - `build_callback_payload`：读 `alarm["alarm_counts"]`（内部场景 ID→计数），`commonParam` 缺省 `{}`，`statusCode = pick_alarm_code(engine, alarm["alarm_counts"])`，`None` → 返回 `None`（不推送），`timestamp = int(time.time())`。
  - `resize_image_b64(b64: str, width: int, height: int) -> str`：`cv2.imdecode` → `cv2.resize` → `cv2.imencode('.jpg')`；解码失败原样返回。
  - `apply_debug_mode(snapshot: dict)`：`is_debug_mode` 为真时 `logger.inner_logger.setLevel(logging.DEBUG)`，否则 `logging.INFO`。

- [ ] **Step 4: 运行纯函数测试** — `python -m pytest tests/test_security_api.py -v -k "callback or resize or debug"`，期望全过。

- [ ] **Step 5: 实现（路由层）**
  - `addUrl`：非 list/空 → `{message:"请求参数错误", resultData:[], statusCode:0}` + HTTP 400；逐项处理，返回 `{message:"请求成功", resultData:[...], statusCode:1}`，每项 `{id, idMessage, success}`。
  - `stopUrl`：非 list/空 → `statusCode:0`；逐项 `manager.stop`。
  - `queryUrl`：`{msg:"请求成功", statusCode:1, resultData: manager.query()}`。
  - `queryConfig`：`{message:"请求成功", statusCode:1, resultData: config.snapshot()}`。
  - `modifyConfig`：非 dict → `statusCode:0`；`config.update(payload)` 失败 → `{message:原因, statusCode:0}` + HTTP 400；成功则 `apply_debug_mode(config.snapshot())` 并返回 `{message:"请求成功", statusCode:1}`。

- [ ] **Step 6: 实现（真实 runner / preflight / 回调投递）**
  - runner 按 `spec.algorithm_code` 分派：behavior 用 `split_behavior_ids(spec.scenario_ids)` 拆 yolo/videomae 后调 `detect_video_combined_stream`；chlor 调 `detect_video_chlor_stream`；water 调 `detect_video_water_stream`（模型路径取 `detect_water.load_config()['water_model']`）。
  - 传入 `skip_frame/alarm_cooldown/window_size/alarm_rate_thr`（来自 `build_engine_kwargs(engine, _config.snapshot())`）、`detect_areas=spec.detect_areas`、`stop_event`、`callback=on_alarm`（behavior 同时传 `alarm_callback=on_alarm`）。
  - `on_alarm(alarm)`：`payload = build_callback_payload(...)`；`payload` 非空且 `spec.callback_url` 非空 → `resultImg` 先按 `pushFrameW/H` 缩放（`resize_image_b64`）；随后 `requests.post(spec.callback_url, json=payload, timeout=5)`，失败只记日志。每次回调顺带调一次 `on_frame()`（fps 统计）。
  - preflight：`cv2.VideoCapture(spec.stream_url)`，最多轮询 3 秒 `isOpened()`（间隔 0.1 秒）；本地路径先判 `os.path.exists`；成功 `release()` 返回 `(True, "")`，失败 `(False, "视频流打开失败")`。

- [ ] **Step 7: 运行通过** — `python -m pytest tests/test_security_api.py -v`，期望 14 passed。

- [ ] **Step 8: 提交**
```bash
git add detect/security_api.py tests/test_security_api.py
git commit -m "feat: 新增 /AI/video/security 六个接口"
```

---

### Task 7: 接线、文档与回归

**Files:**
- Modify: `detect/app.py`（仅注册蓝图）
- Modify: `README.md`、`basic_run.md`（新增接口与告警码表）
- Modify: `requirements.txt`（追加 `pytest` 到新 `requirements-dev.txt`，不动运行依赖）
- Test: `tests/test_legacy_routes.py`

**Interfaces:**
- Consumes: `security_api.security_bp`
- Produces: `app` 同时挂载旧 4 路由与新 6 路由

- [ ] **Step 1: 写失败测试**

```python
from __future__ import annotations
import pytest
from app import app


@pytest.fixture
def client():
    return app.test_client()


def test_legacy_scenarios_route_unchanged(client):
    body = client.get("/AI/realtime_analysis/v1/scenarios").get_json()
    assert body["statusCode"] == 0
    assert {s["scenario_type"] for s in body["result"]["scenarios"]} == {0, 1}


def test_new_routes_registered(client):
    assert client.post("/AI/video/security/heart").get_json()["statusCode"] == 1
```

- [ ] **Step 2: 运行确认失败** — `python -m pytest tests/test_legacy_routes.py -v`（`/AI/video/security/heart` 404）。

- [ ] **Step 3: 实现**
  - `detect/app.py`：`from security_api import security_bp` + `app.register_blueprint(security_bp)`（放在 `app = Flask(__name__)` 之后，其余不动）。
  - `requirements-dev.txt`：内容 `pytest`。
  - `README.md`/`basic_run.md`：补 `/AI/video/security/*` 六个接口、告警码表（103/40/39/41/42/45/52/101/102/104/105、57/54/55/56、180/181）、"一个 id 一个算法"、"推流暂未实现"三条说明。
  - `config/xxx.json`、`models/yolo/water_steam.pt`：随 Task 3 一并 `git add`（模型入库是已确认决定）。

- [ ] **Step 4: 运行通过** — 2 passed；再 `python -m pytest tests/ -v` 全绿；`python -c "import app"` 无错。

- [ ] **Step 5: 手工冒烟**（记录在 `basic_run.md`）
```bash
curl -s -X POST localhost:10235/AI/video/security/addUrl -H 'Content-Type: application/json' \
  -d '[{"id":"t1","streamUrl":"/app/panpa_test.mp4","algorithmCode":0,"objectClassId":[0,1,2],"polPoints":[],"callBackUrl":"http://127.0.0.1:5000/api/behavior_analysis/v1/result"}]'
curl -s localhost:10235/AI/video/security/queryUrl
curl -s -X POST localhost:10235/AI/video/security/stopUrl -H 'Content-Type: application/json' -d '[{"id":"t1"}]'
```
期望：`addUrl` 返回 `success:true`；`queryUrl` 出现 `t1`；回调服务 `test/test_server.py` 收到含 `oriImg/resultImg/statusCode` 的 POST；`stopUrl` 后 `queryUrl` 为空。

- [ ] **Step 6: 提交**
```bash
git add detect/app.py README.md basic_run.md requirements-dev.txt tests/test_legacy_routes.py models/yolo/water_steam.pt
git commit -m "feat: 挂载安全接口蓝图并更新文档"
```

---

### Task 8: 全量自检与收尾

**Files:**
- Modify: 按自检结果就地修复

- [ ] **Step 1: 跑全部测试** — `python -m pytest tests/ -v`，期望全绿。
- [ ] **Step 2: 静态检查** — `python -m compileall detect tests`，无语法错误；`grep -rn "match \|= |None|list\[" detect/security_*.py detect/alarm_mapping.py detect/task_manager.py` 确认无 3.9+ 语法（`from __future__ import annotations` 已覆盖注解）。
- [ ] **Step 3: 旧接口回归** — 用 `config/xxx.json` 的 payload 打 `/AI/realtime_analysis/v1/detect_stream`，响应字段与改动前一致（`statusCode:0`, `result.video`）。
- [ ] **Step 4: 差异统计** — `git diff --stat fuse`，确认旧接口相关代码改动只限 `detect_behavior.py`/`detect_chlor.py` 的新增参数与 `ori_img`。
- [ ] **Step 5: 提交** — `git commit -am "chore: 适配自检修复"`（无改动则跳过）。


---

### Task 9: 单图检测扩展（新增需求）

**Files:**
- Create: `detect/detect_image.py`
- Modify: `detect/alarm_mapping.py`（`IMAGE_UNSUPPORTED_SCENARIO_IDS`、`image_unsupported_ids`、`image_unsupported_object_ids`）
- Modify: `detect/task_manager.py`（`TaskSpec.image`）
- Modify: `detect/security_api.py`（`build_task_spec` 图片模式、`preflight`、`runner` 单次分支）
- Modify: `adapt.md`、`README.md`、设计文档 §10
- Test: `tests/test_detect_image.py`、`tests/test_security_api.py`

**契约：** `streamUrl` 为空且 `image` 非空 → 单图；`streamUrl` 优先；裸 base64（无 `data:` 前缀），≤10MB；结果走回调；行为 `8/9/10/11` 不支持。

- [x] 测试先行：`decode_image` 形态、超限、`evaluate_frame` 三引擎、区域过滤、API 层图片模式
- [x] 实现：解码 → 推理 → 判定 → 画图 → 回调 → 任务结束
- [x] 验证：`pytest tests/ -q` → 74 passed；实机用 `/tmp/panpa_frame.jpg` 与 base64 各跑一次，回调 `statusCode=103` 且 ori/result 两张图落盘
- [x] 提交

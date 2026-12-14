# 安全视频分析接口适配设计（adapt.md）

- 日期：2026-12-14
- 分支：`feat/adapt`（从 `fuse` 切出）
- 状态：待评审

## 1. 意图

现有服务对外提供 `/AI/realtime_analysis/v1/*`，按视频 URL 管理任务、回调格式自定义。本次要新增一套对接方既定契约
`/AI/video/security/*`（adapt.md），按 `id` 管理任务、按 `algorithmCode` 分派算法、按 `objectClassId` 选类别、
按 `polPoints` 选区域，回调带 `oriImg`/`resultImg` 与告警码 `statusCode`。

**旧接口保留并存**，新契约以适配层实现，不改动现有引擎对外行为。

## 2. 目标 / 非目标

### 目标
1. 新增 6 个接口：`addUrl`、`stopUrl`、`heart`、`queryUrl`、`queryConfig`、`modifyConfig`。
2. 支持 `algorithmCode`：0 行为、5 氯碱、6 水迹水汽；7（关系）返回不支持。
3. 任务按 `id` 管理，一个 `id` 对应一个算法任务；支持查询、停止。
4. 回调格式：`{commonParam, id, oriImg, resultImg, statusCode, timestamp}`，`statusCode` 为告警码。
5. 新增水迹水汽检测引擎（`models/yolo/water_steam.pt`）。
6. 运行时配置：`queryConfig` 读取、`modifyConfig` 修改并持久化。

### 非目标
- 不实现 `doPushStream` 推流（参数接收、原样回显，`pushStreamUrl` 只记录）——后续单独加。
- 不实现 `algorithmCode=7`（关系）。
- 不改动 `/AI/realtime_analysis/v1/*` 的任何请求/响应行为。
- 不做鉴权、签名、重试队列、推流编码。

### 反目标（做了也算失败）
- 为对接把旧接口的 `statusCode` 语义（0=成功）改掉——新旧两套语义必须各自成立。
- 在新路由里复制检测循环，导致同一逻辑三份。
- 为适配重写 `detect_behavior` 的 YOLO/VideoMAE 双线程与告警融合。

## 3. 约束

- Python 3.8（容器内）/ 3.10（开发环境），Flask，单进程多线程。
- 三套引擎签名已基本一致：`(video, model_path, ids, callback=, detect_areas=, stop_event=)`。
- 现有告警回调只产出标注图 `alarm_img`，无原始帧；`scenarios` 以中文名为 key，不带场景 ID。
- 现有告警冷却 5 秒、图片保存 `alert_images/`。
- 检测线程必须可被 `stop_event` 打断，停止后从注册表移除。

## 4. 方案

### A. 薄适配层（选定）
新增 `detect/security_api.py`（Blueprint）、`detect/task_manager.py`（任务注册表）、`detect/alarm_mapping.py`（映射表）、
`detect/security_config.py`（运行配置）；新增 `detect/detect_water.py` + `detect/scenarios_water.py`（照 `chlor` 结构）。
引擎仅在回调出口增加原始帧字段。

- 优点：协议差异集中在一层；旧接口零改动；新增算法=再加一个同构模块。
- 代价：引擎回调需补 `ori_img` 字段（约 3 处小改）。

### B. 统一引擎抽象
抽 `Detector` 接口，新旧路由共用。更干净，但要动 `detect_behavior` 核心循环，旧接口需回归，工作量数倍。

### C. 新路由内复制检测循环
最快，三份近似代码并存，阈值/画图需三处同步。否决。

## 5. 设计

### 5.1 模块

| 文件 | 职责 |
|---|---|
| `detect/security_api.py` | 6 个路由，入参校验、响应封装 |
| `detect/task_manager.py` | `id → Task` 注册表、线程启停、统计、并发上限 |
| `detect/alarm_mapping.py` | `objectClassId↔内部场景ID`、`场景ID→告警码`、`algorithmCode→引擎` |
| `detect/security_config.py` | 运行配置读写（`config/security_config.json`） |
| `detect/detect_water.py` | 水迹水汽流式检测（克隆 chlor 结构） |
| `detect/scenarios_water.py` | 水迹/水汽判定 + `WATER_ALARM_NAMES` |

`detect/app.py` 仅 `app.register_blueprint(security_bp)`。

### 5.2 任务模型

```
Task {
  id, stream_url, algorithm_code, object_class_ids[], pol_points(原始),
  detect_areas(归一化), do_push_stream, push_stream_url, is_hw_stream,
  common_param{}, callback_url,
  start_ts, stop_event, threads[], state(1运行/0停止), msg,
  fps(滚动统计), frame_count, live_ms
}
_active_tasks: dict[id, Task] + 锁
```

规则：
- **一个 `id` 只对应一个算法**（按 adapt.md"每个请求 id 唯一"）。同一 `id` 再加不同 `algorithmCode` → `success=false, "id已存在"`。同一条流要跑多个算法就发多个不同 `id`。
- `id` 重复 → `success=false, "id已存在"`。
- 有效任务数（按 `id` 计）≥ `pipeConcurrency` → `success=false, "并发已达上限"`。
- `objectClassId` 为空 → 该 `algorithmCode` 下全部类别。
- `addUrl` 同步等待流打开，最多 3 秒：字段校验/并发/模型加载/`VideoCapture.isOpened()` 任一失败 → 当场 `success=false` 并回滚注册；等到打开即返回 `success=true`，不等首帧、不等推理。
- 停止：置 `stop_event`，有限超时 join（默认 5 秒），移除注册表；`id` 不存在 → `success=false`。
- 运行期异常（流中断重连失败、线程全退出）：`state=0`、`msg` 记原因，从 `queryUrl` 结果中移除，日志告警。

### 5.3 algorithmCode 分派

| code | 引擎 | 内部场景 ID | 告警码 |
|---|---|---|---|
| 0 | `detect_video_combined_stream` | 见 5.4 | 见 5.4 |
| 5 | `detect_video_chlor_stream` | 0结晶/1火焰/2烟雾/3软管断流 | 57/54/55/56 |
| 6 | `detect_video_water_stream` | 0水迹/1水汽 | 180/181 |
| 7 | 不支持 → `success=false` | — | — |

### 5.4 行为映射（algorithmCode=0）

`objectClassId → 内部场景 ID`：

| objectClassId | 语义 | 内部 ID |
|---|---|---|
| 0 | 人员入侵 | 0 |
| 1 | 聚集 | 7 |
| 2 | 未戴安全帽 | 1 |
| 3 | 未穿工作服 | 2 |
| 4 | 睡岗 | 8 |
| 5 | 离岗 | 9 |
| 6 | 攀爬 | 10 (VideoMAE) |
| 9 | 打电话 | 3 |
| 10 | 抽烟 | 4 |
| 13 | 摔倒 | 5 |
| 14 | 未戴安全带 | 6 |

`内部场景 ID → 告警码`：

| 内部 ID | 语义 | 告警码 |
|---|---|---|
| 0 | 入侵 | 103 |
| 1 | 未戴安全帽 | 40 |
| 2 | 未穿工作服 | 39 |
| 3 | 打电话 | 41 |
| 4 | 抽烟 | 42 |
| 5 | 摔倒 | 45 |
| 6 | 未戴安全带 | 52 |
| 7 | 聚集 | 101 |
| 8 | 睡岗 | 102 |
| 9 | 离岗 | 104 |
| 10 | 攀爬 | 105 |
| 11 | 打架 | **无码，不推送** |

一帧多场景命中：按固定顺序取**首个**命中告警码推送（顺序 103,40,39,41,42,45,52,101,102,104,105），
`resultImg` 中仍绘制全部命中框与统计面板。理由：回调 `statusCode` 是单值，多码需多次回调，
对接方未定义多事件语义，避免重复告警轰炸。

### 5.5 边界归一化

- `polPoints`：接受 `[[x1,y1,...], ...]`（多边形列表，每项 4 点扁平数组）；也接受单个扁平多边形。
  统一转现有 `detect_areas` 格式 `[[x1,y1,x2,y2,x3,y3,x4,y4], ...]`；空/非法 → 全域（沿用现有 `check_det_in_area` 的容错）。
- `objectClassId`：未知值 → 该项 `success=false, "objectClassId 不支持"`。
- 非法 `streamUrl`/`callBackUrl` → `success=false`，不影响同批其他项。

### 5.6 回调

```
POST callBackUrl
{ commonParam:{}, id:"ID", oriImg:"<base64 jpg>", resultImg:"<base64 jpg>",
  statusCode:101, timestamp:1720000000 }
```

- `oriImg` = 触发帧原始画面；`resultImg` = 标注帧（框+左上统计面板）。
- 告警频率沿用现有 5 秒冷却（`alarm_tiem_interval` 可调）。
- 新任务**不**推送周期心跳；`heart` 是对接方调用我们的入站接口。旧任务的 30s 心跳行为保持不变。
- 回调失败仅记录日志，不重试（非目标）。

引擎侧改动：`detect_behavior` 融合告警回调补 `ori_img`（原始帧 base64）；`detect_chlor`、`detect_water` 回调补 `ori_img`。

### 5.7 接口契约

**POST `/AI/video/security/addUrl`**
- 入参：`[{id, streamUrl, doPushStream, pushStreamUrl, algorithmCode, polPoints, objectClassId, isHwStream, commonParam, callBackUrl}]`
- 出参：`{message:"请求成功", resultData:[{id, idMessage, success}], statusCode:1}`
- 请求体不是数组或为空 → `statusCode:0`。
- `success=true` 表示：已登记、线程已启动、视频流已成功打开（等待上限 3 秒）。`idMessage` 在成功时写"任务已启动"，失败时写具体原因（`id已存在` / `并发已达上限` / `objectClassId 不支持` / `模型加载失败` / `视频流打开失败`）。
- 单条失败不影响同批其他项；`statusCode` 仍为 `1`（请求被正确处理）。

**POST `/AI/video/security/stopUrl`**
- 入参：`[{id}]`；出参同 addUrl 形状。

**POST/GET `/AI/video/security/heart`**
- 出参：`{message:"请求成功", statusCode:1}`。

**GET/POST `/AI/video/security/queryUrl`**
- 出参：`{msg:"请求成功", statusCode:1, resultData:[{id, streamUrl, algorithmCode:[...], objectClassId:[[...]], isPushStream, pushStreamUrl, recognitionRegion, liveMilliseconds, fps, msg:"正在运行", startTimestamp, state:1}]}`
- `algorithmCode` 为已启动算法列表；`liveMilliseconds`、`fps` 由任务统计得出（fps 为 5 秒滚动窗口）。

**GET `/AI/video/security/queryConfig`**
- 出参：`{message:"请求成功", statusCode:1, resultData:{alarm_tiem_interval, infermodel_skip_frame, is_debug_mode, pipeConcurrency, pull_skip_frame, pushFrameH, pushFrameW, threshold_alarm_framenumber, threshold_alarm_rate}}`

**POST `/AI/video/security/modifyConfig`**
- 入参：上面 9 项 + `area_threshold`、`is_area_filtering`，支持部分更新。
- 出参：`{message:"请求成功", statusCode:1}`；非法值 → `statusCode:0`。

### 5.8 运行时配置

`config/security_config.json`（新增，默认值）：

```json
{
  "alarm_tiem_interval": 5,
  "infermodel_skip_frame": 3,
  "pull_skip_frame": 0,
  "pipeConcurrency": 16,
  "threshold_alarm_framenumber": 20,
  "threshold_alarm_rate": 0.1,
  "is_debug_mode": false,
  "pushFrameW": 1920,
  "pushFrameH": 1080,
  "area_threshold": 10000,
  "is_area_filtering": true
}
```

- 生效范围：**仅新接口任务**（旧接口仍读 `config/behvior_config.json` 等）。

| 字段 | 语义 | 本期处理 |
|---|---|---|
| `alarm_tiem_interval` | 告警冷却（秒） | **真生效**：传给引擎冷却 |
| `infermodel_skip_frame` | 推理跳帧 | **真生效**：传给引擎 `skip_frame` |
| `threshold_alarm_framenumber` | 时序告警帧窗口 | **真生效**：映射现有 `window_size` |
| `threshold_alarm_rate` | 告警率阈值 | **真生效**：映射现有 `alarm_rate_thr` |
| `pipeConcurrency` | 最大并发任务数（按 id） | **真生效**：准入校验 |
| `is_debug_mode` | 调试日志 | **真生效**：开关引擎 debug 日志 |
| `pushFrameW/H` | 标注图缩放尺寸 | **真生效**：仅缩放 `resultImg` |
| `pull_skip_frame` | 拉流跳帧 | 只存取回显（现有只在推理层跳帧） |
| `area_threshold` | 最小框面积 | 只存取回显 |
| `is_area_filtering` | 区域过滤开关 | 只存取回显（区域过滤仍由 `polPoints` 是否为空决定） |

- 生效口径（实现后修订）：`is_debug_mode`、`pipeConcurrency` 立即热生效；`alarm_tiem_interval`、`infermodel_skip_frame` 对之后新建的任务生效；`threshold_alarm_framenumber`/`threshold_alarm_rate` 仅参与本地视频的整段告警率判定；`pushFrameW/H` 每次回调生效；`pull_skip_frame`/`area_threshold`/`is_area_filtering` 仅存取回显。
- 持久化：`modifyConfig` 成功后原子写回 `config/security_config.json`，重启沿用。

### 5.9 响应语义

- 外层 `statusCode`：`1` 正常、`0` 异常（与旧接口 `0`=成功相反，新旧各自独立）。
- 回调 `statusCode`：告警码，非响应码。

## 6. 数据流

```
addUrl → task_manager.register(id) → 每 algorithmCode 起 1 线程
      → 引擎(behavior/chlor/water) → 告警回调(fused alarm)
      → adapter: 场景ID→告警码、原始帧→oriImg、标注帧→resultImg
      → POST callBackUrl
stopUrl → stop_event.set() → join → 注销
```

## 7. 已定实现细节

1. `oriImg` 用原图 jpg q=85，不做缩放；`resultImg` 按 `pushFrameW/H` 缩放。
2. `fps` 由适配层的轻量帧计数回调统计，5 秒滚动窗口；不改旧接口。
3. `startTimestamp` 用秒级 epoch；`liveMilliseconds` = 当前时间 − 启动时间。
4. `queryUrl` 只列 `state=1` 的任务。
5. `stopUrl` 先置 `stop_event` 再有限超时 join（默认 5 秒），避免请求卡死。
6. 水迹水汽阈值沿用 chlor 的 0.5。
7. `statusCode:0` 的 HTTP 状态码：`400`（入参不合法）；服务端异常 `500`。
8. `recognitionRegion` 原样回显入参 `polPoints`。
9. `isHwStream` 只接收记录，不透传引擎。
10. 线程内初始化失败：不入注册表（`addUrl` 当场失败）或运行中断则 `state=0` 后移除。
11. 同一 `id` 只起一路 `VideoCapture`；不同 `id` 即使同流也各自拉流。

## 8. 验收

- 旧接口 4 条路由请求/响应不变（回归比对）。
- `addUrl` 一 id 起 0+5+6 三算法，回调字段齐全，`statusCode` 为 39/40/.../180/181 中对应码。
- `stopUrl` 后线程退出、`queryUrl` 不再列出。
- `modifyConfig` 改 `alarm_tiem_interval` 后告警间隔变化；重启后仍生效（持久化）。
- 非法入参不 500：返回 `statusCode:0`。

## 10. 单图检测（扩展，已确认）

- 触发：`addUrl` 的 `streamUrl` 为空且 `image` 非空；`streamUrl` 非空时忽略 `image`（流优先）。
- `image` 值：本地文件路径，或不带 `data:` 前缀的裸 base64；上限 10MB（按解码前字符串长度与解码后字节双重判断）。
- 结果出口：与流式一致，走 `callBackUrl` 异步回调；`addUrl` 语义不变。
- 支持的类别（`objectClassId` 口径）：
  - `algorithmCode=0`：`0/1/2/3/9/10/13/14`（内部场景 `0/7/1/2/3/4/5/6`）；`4`(睡岗)、`5`(离岗) 依赖岗位历史，`6`(攀爬) 属 VideoMAE，单图不支持，请求时该条 `success=false`。
  - `algorithmCode=5`：`0-3` 全支持；`algorithmCode=6`：`0-1` 全支持。
- 任务生命周期：单次执行，跑完即从注册表移除（与本地 mp4 播完一致），`queryUrl` 仅在执行瞬间可见。
- 实现：新增 `detect/detect_image.py`，复用 `scenarios_*` 判定函数与 `drawing_utils` 绘制；`TaskSpec` 增加 `image` 字段；`preflight` 在图片模式下校验可解码与大小，不做流探测。

# 行为分析服务 (Behavior Analysis)

基于 YOLO + VideoMAE 的智能行为分析检测服务，支持实时视频流和视频文件的行为识别与告警。

## 功能特性

- **YOLO 场景检测** (ID 0-8): 人员入侵、安全帽、工装、打电话、抽烟、跌倒、安全带、睡岗、移动打电话
- **VideoMAE 行为识别** (ID 10-11): 攀爬、打架
- **并行检测**: YOLO 和 VideoMAE 并行运行，告警融合
- **实时告警**: 支持 RTSP 流实时检测和告警推送 (SSE)
- **目标跟踪**: OC-Sort 跟踪器，支持跨帧目标关联
- **区域检测**: 支持自定义检测区域（多边形）
- **告警图片**: 自动保存告警帧图片，包含检测框和统计面板

## 项目结构

```
behavior_analysis/
├── config/
│   └── config.json          # 配置文件
├── detect/
│   ├── app.py               # Flask API 服务
│   ├── detect_behavior.py   # 核心检测逻辑
│   ├── scenarios.py         # 场景检测函数
│   ├── drawing_utils.py     # 绘图工具（检测框、统计面板）
│   ├── logger.py            # 日志配置
│   └── rules/
│       └── phone_tracking_manager.py  # 移动打电话检测
├── models/
│   ├── yolo/                # YOLO 模型
│   └── videomae/            # VideoMAE 模型
├── resource/
│   ├── ai.ttf               # 字体文件
│   ├── logo.png             # Logo 图片
│   └── logo_en.png          # 英文 Logo
├── alert_images/            # 告警图片输出目录
├── logs/                    # 日志目录
├── requirements.txt         # 依赖列表
└── start_service.sh         # 启动脚本
```

## 环境要求

- Python 3.10+
- Conda 环境: `videomae_fune`

## 依赖

```
flask
ultralytics
opencv-python-headless
torch
torchvision
transformers
pillow
numpy
requests
boxmot
```

## 安装

```bash
# 激活 conda 环境
conda activate videomae_fune

# 安装依赖
pip install -r requirements.txt
```

## 启动服务

```bash
# 方式1: 直接启动
cd detect
python app.py

# 方式2: 使用启动脚本
bash start_service.sh
```

服务默认运行在 `http://0.0.0.0:10235`

## API 接口

### POST `/AI/realtime_analysis/v1/detect`

统一检测接口（仅支持视频输入）

**请求格式:**
```json
{
    "video": "path/rtsp://...",
    "scenario_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11],
    "detect_areas": [[x1,y1,x2,y2,x3,y3,x4,y4], ...]
}
```

**参数说明:**
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| video | string | 是 | 视频路径或 RTSP 流地址 |
| scenario_ids | list | 否 | 场景 ID 列表，默认全部 |
| detect_areas | list | 否 | 检测区域多边形顶点坐标 |

**场景 ID 说明:**
| ID | 场景 | 检测方式 |
|----|------|----------|
| 0 | 人员入侵 | YOLO |
| 1 | 未戴安全帽 | YOLO |
| 2 | 未穿工装 | YOLO |
| 3 | 打电话 | YOLO |
| 4 | 抽烟 | YOLO |
| 5 | 跌倒 | YOLO |
| 6 | 未系安全带 | YOLO |
| 7 | 睡岗 | YOLO |
| 8 | 移动打电话 | YOLO |
| 10 | 攀爬 | VideoMAE |
| 11 | 打架 | VideoMAE |

**响应格式:**
```json
{
    "cost": 1.23,
    "statusCode": 0,
    "statusMsg": "success",
    "result": {
        "has_alarm": true,
        "scenarios": {"未戴安全帽": 1},
        "behavior": {"class": "climb", "confidence": 0.95},
        "detections_count": 5,
        "image_view_base64": "..."
    }
}
```

### POST `/AI/realtime_analysis/v1/detect_stream`

SSE 流式检测接口，实时推送告警

### GET `/AI/realtime_analysis/v1/scenarios`

获取支持的场景列表

## 配置说明

`config/config.json`:
```json
{
    "yolo_model": "./models/yolo/sevnce_cls13_1280_20260604.pt",
    "videomae_model": "./models/videomae",
    "videomae": {
        "num_frames": 16,
        "threshold": 0.7,
        "device": "auto"
    },
    "tracker": {
        "min_conf": 0.3,
        "delta_t": 3,
        "inertia": 0.1,
        "min_hits": 1
    }
}
```

## 告警图片

告警图片保存在 `alert_images/` 目录，包含:
- 检测框（绿色普通框，红色告警框）
- 左上角统计面板（显示各类告警计数）

文件名格式: `alarm_{时间}_f{帧号}_{告警描述}.jpg`

## Docker 部署

```bash
docker build -t behavior_analysis .
docker run -p 10235:10235 behavior_analysis
```

## 安全视频分析接口（`/AI/video/security`）

对接 adapt.md 契约，与旧接口 `AI/realtime_analysis/v1/*` 并存。**一个 `id` 只对应一个算法任务**，同一条流跑多个算法请用多个 `id`。

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/AI/video/security/addUrl` | 批量添加任务（`id/streamUrl/algorithmCode/polPoints/objectClassId/callBackUrl/commonParam`） |
| POST | `/AI/video/security/stopUrl` | 批量停止任务（`[{"id": "..."}]`） |
| GET/POST | `/AI/video/security/heart` | 心跳 |
| GET/POST | `/AI/video/security/queryUrl` | 查询运行中任务（fps / liveMilliseconds / state 等） |
| GET | `/AI/video/security/queryConfig` | 查询运行配置 |
| POST | `/AI/video/security/modifyConfig` | 修改运行配置（部分更新，持久化到 `config/security_config.json`） |

`algorithmCode`：`0` 人体行为、`5` 氯碱场景、`6` 水迹水汽（`7` 关系暂不支持）。

`objectClassId`（algorithmCode=0）：`0` 入侵、`1` 聚集、`2` 未戴安全帽、`3` 未穿工作服、`4` 睡岗、`5` 离岗、`6` 攀爬、`9` 打电话、`10` 抽烟、`13` 摔倒、`14` 未戴安全带；为空表示全部。

回调推送（POST 到 `callBackUrl`）：

```json
{
  "commonParam": {},
  "id": "ID",
  "oriImg": "<base64 jpg 原始帧>",
  "resultImg": "<base64 jpg 标注帧>",
  "statusCode": 101,
  "timestamp": 1720000000
}
```

告警码：

| 类别 | 告警码 |
|------|--------|
| 人体行为 | 39 未穿工作服、40 未戴安全帽、41 电话、42 抽烟、45 摔倒、52 未戴安全带、101 聚集、102 睡岗、103 入侵、104 离岗、105 攀爬 |
| 氯碱场景 | 57 结晶、54 火焰、55 烟雾、56 软管断流 |
| 水迹水汽 | 180 水迹、181 水汽 |

说明：
1. 一个 `id` 一个算法，重复 `id` 返回 `success=false`。
2. `doPushStream` / `pushStreamUrl` / `isHwStream` 当前只接收与回显，**推流尚未实现**。
3. 打架（内部场景 11）在 adapt.md 中无告警码，不推送回调。

### 配置项生效口径（重要）

| 配置项 | 生效方式 | 说明 |
|--------|----------|------|
| `is_debug_mode` | 立即热生效 | 改完立即影响日志级别（含旧接口日志） |
| `pipeConcurrency` | 立即热生效 | 每次 `addUrl` 准入时按当前值判断 |
| `alarm_tiem_interval` | 新建任务生效 | 告警冷却秒数，**支持任意 >0 的值（不再被截断到 5 秒），设为 0 表示无冷却**；已运行任务的冷却不变 |
| `infermodel_skip_frame` | 新建任务生效 | 传给引擎 `skip_frame` |
| `threshold_alarm_framenumber` / `threshold_alarm_rate` | 仅最终判定 | 只用于本地视频结束时"整段告警率"判定，流式场景不产生可观察影响 |
| `pushFrameW` / `pushFrameH` | 每次回调生效 | 只缩放 `resultImg`，`oriImg` 保持原图 |
| `pull_skip_frame` / `area_threshold` / `is_area_filtering` | 仅存取回显 | 本期不驱动检测行为 |

说明：`alarm_tiem_interval` 对行为算法的融合告警与 VideoMAE 告警均生效（同一冷却值）。

### 单图检测（addUrl 扩展）

`streamUrl` 为空、`image` 非空时按单图处理；`streamUrl` 非空则忽略 `image`（流优先）。

```json
[{
  "id": "img1",
  "streamUrl": "",
  "image": "/data/test.jpg",
  "algorithmCode": 0,
  "objectClassId": [0, 2],
  "polPoints": [],
  "callBackUrl": "http://127.0.0.1:5001/cb"
}]
```

- `image`：本地图片路径，或**不带** `data:image/...;base64,` 前缀的裸 base64；上限 10MB
- 结果仍走 `callBackUrl` 异步回调（`oriImg` / `resultImg` / `statusCode`）
- 支持：行为 `0/1/2/3/9/10/13/14`（空则不传自动收敛）、氯碱 `0-3`、水迹水汽 `0-1`
- 不支持：`4` 睡岗、`5` 离岗（需岗位历史）、`6` 攀爬（VideoMAE 需视频）；显式请求返回 `success=false`
- 任务执行一次即结束，`queryUrl` 只在执行瞬间可见

### 每类置信度阈值（`class_thresholds`）

三个模型各自在自己的配置文件里配置 `class_thresholds`，键为**类别名**（也接受数字类别 ID），值为置信度下限：

| 配置文件 | 可用类别名 |
|---|---|
| `config/behvior_config.json` | `person` `head` `helmet` `clothes_red` `clothes_gray` `clothes_yellow` `clothes_blue` `clothes_similar` `clothes_reflective` `phone` `smoking` `down` `safety_belt` |
| `config/chlor_config.json` | `crystallize` `fire` `smoke` `hose_hose` |
| `config/water_config.json` | `water` `smoke`（`smoke` 即"水汽"） |

示例（水迹水汽，把"水汽"阈值降到 0.3，其余不动）：

```json
{
  "water_model": "./models/yolo/water_steam.pt",
  "class_thresholds": { "smoke": 0.3 }
}
```

规则：
- 行为算法：`class_thresholds` 作为检测过滤门槛（未列出的类别不过滤；空对象 `{}` 等于关闭过滤）
- 氯碱 / 水迹水汽：`class_thresholds` 覆盖原有 `crystal_thresh/fire_thresh/smoking_thresh/hose_thresh`、`water_thresh/steam_thresh`（旧键保留兼容，默认 0.5）
- 生效时机：下次 `addUrl` / 下次加载配置时生效（运行中的流式任务不受影响）

### 单图告警图片

单图模式命中告警时也会把标注图落到 `alert_images/`，文件名：`image_alarm_{时间}_{id}_status{告警码}.jpg`
（多场景同时命中时文件名会拼接多个码，例如 `status103+101`）。

注意：回调里的 `statusCode` 是**单值**，按优先级取首个命中（103 入侵 > 40 > 39 > 41 > 42 > 45 > 52 > 101 聚集 > 102 > 104 > 105）。
因此"入侵 + 聚集"同时命中时，回调给 103，文件名给 103+101，面板里两个都会显示。

### 换模型 / 裁剪模型类别

引擎启动时会读取模型自带的 `model.names`，按**类别名**建立「模型类别 ID → 场景 ID」映射，因此：

- 类别顺序变了不用改代码
- 模型只保留部分类别也能用（缺的类别计数恒为 0，不会误报）

可识别的类别名：

| 引擎 | 类别名 → 场景 |
|---|---|
| 氯碱 | `crystallize`→结晶(57)、`fire`→火焰(54)、`smoke`→烟雾(55)、`hose_hose`/`hose`→软管(56) |
| 水迹水汽 | `water`→水迹(180)、`smoke`/`steam`→水汽(181) |

例：新氯碱模型只有 `{0:'fire', 1:'smoke'}` → 映射为 `{0:火焰, 1:烟雾}`，火焰回调 54、烟雾回调 55；
请求结晶(`objectClassId=0`)或软管(`3`)时计数恒为 0，不会报错，也不会误报。

部署时换模型见上节"挂载宿主机目录"；`config/*.json` 里的 `class_thresholds` 按类别名写，换模型后仍然有效。

### addUrl 的模型能力校验

`addUrl` 会读取模型自带的类别名（首次读取后缓存，之后不再加载模型），据此校验请求的类别：

- **显式请求模型没有的类别** → 该条 `success=false, "当前模型不支持该类别(objectClassId): [...]"`
- **不传 `objectClassId`** → 自动收敛到模型实际支持的类别，不会因为缺类导致整条失败
- 读取不到类别名（模型缺失/损坏）→ 跳过校验，交给预检/运行期报错

例：当前行为模型类别为 `person/head/helmet/clothes_*/phone/smoking/down/safety_belt`（**没有 sleeping**），
所以请求睡岗 `objectClassId:[4]` 会被直接拒绝；不传则自动不包含睡岗。

### 连续确认帧数（`confirm_frames`）

流式模式下，某场景需**连续 N 个处理帧**都命中才真正告警；中途漏一帧计数清零。用于压掉单帧抖动造成的误报。

配置在各自 config 里（键可以是场景 ID 或名称，如 `"0"` 或 `"人员入侵"`）：

```json
// config/behvior_config.json
"confirm_frames": { "0": 3, "1": 3, "2": 3, "3": 3, "4": 3, "5": 3, "6": 3, "7": 3, "8": 1, "9": 1 },
"confirm_frames_default": 1

// config/chlor_config.json
"confirm_frames": { "0": 2, "1": 2, "2": 2, "3": 2 }

// config/water_config.json
"confirm_frames": { "0": 2, "1": 2 }
```

要点：
- 值为 1 或未列出（且 `confirm_frames_default=1`）= 不确认，命中即告警（旧行为）
- 睡岗(8)/离岗(9) 本身已有 30 帧计数阈值，默认给 1 避免二次叠加
- 计数状态**按任务独立**（每个流一个状态字典），多路任务互不影响
- **单图模式不受影响**：单图没有"连续帧"，仍然单帧命中即告警
- 处理帧间隔由 `infermodel_skip_frame` 决定（默认 3，即每 3 帧推理一次）；N=3 大约对应 9 帧原始画面

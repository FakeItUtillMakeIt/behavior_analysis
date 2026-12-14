docker run -d --name behavior_analysis_v2.3 -v /etc/localtime:/etc/localtime:ro  --restart always -p 10233:10233 behavior_analysis:2.3 /bin/bash /root/start.sh

# 安全视频分析接口冒烟（本地）
# 1) 启动服务
#    cd detect && python app.py        # 监听 0.0.0.0:10235

# 2) 添加任务（4000 端口示例回调服务见 test/test_server.py）
curl -s -X POST localhost:10235/AI/video/security/addUrl -H 'Content-Type: application/json' \
  -d '[{"id":"t1","streamUrl":"/app/panpa_test.mp4","algorithmCode":0,"objectClassId":[0,1,2],"polPoints":[],"callBackUrl":"http://127.0.0.1:5000/api/behavior_analysis/v1/result"}]'

# 3) 查询 / 停止
curl -s localhost:10235/AI/video/security/queryUrl
curl -s -X POST localhost:10235/AI/video/security/stopUrl -H 'Content-Type: application/json' -d '[{"id":"t1"}]'

# 期望：addUrl 返回 success:true；queryUrl 出现 t1；回调服务收到含 oriImg/resultImg/statusCode 的 POST；stopUrl 后 queryUrl 为空。


## adapt-realtime-v1.0

镜像：`behavior_analysis:adapt`（6.14G，Python 3.10 + torch 2.7.1+cu118，GPU/CPU 通用）
对外接口：`/AI/video/security/*`（新增，adapt.md 契约）+ `/AI/realtime_analysis/v1/*`（旧接口保留）
容器内监听端口：`10235`（可用 `-e PORT=xxxx` 覆盖）

### 1. 有 GPU 部署（推荐）

```bash
docker run -d --name behavior_analysis_adapt \
  --gpus all \
  --restart always \
  -p 10235:10235 \
  -v /etc/localtime:/etc/localtime:ro \
  -v /data/models:/app/models \
  -v /data/config:/app/config \
  -v /data/alert_images:/app/alert_images \
  behavior_analysis:adapt
```

宿主机需已安装 `nvidia-container-toolkit`（`docker run --gpus all ...` 能跑通即可）。

### 2. 无 GPU 部署

去掉 `--gpus all` 即可，同一镜像会自动回落到 CPU：

```bash
docker run -d --name behavior_analysis_adapt \
  --restart always \
  -p 10235:10235 \
  -v /etc/localtime:/etc/localtime:ro \
  -v /data/models:/app/models \
  -v /data/config:/app/config \
  -v /data/alert_images:/app/alert_images \
  behavior_analysis:adapt
```

### 3. 换端口 / 换目录

```bash
# 端口被占用时（例如宿主机 10235 被其他服务占用）
docker run -d --name behavior_analysis_adapt --gpus all --restart always \
  -e PORT=10236 -p 10236:10236 \
  -v /data/models:/app/models -v /data/config:/app/config \
  behavior_analysis:adapt
```

### 4. 挂载说明

| 容器路径 | 用途 | 是否必须 |
|---|---|---|
| `/app/models` | 模型目录（`yolo/*.pt`、`videomae/`）；不挂则用镜像内置模型 | 换模型时挂 |
| `/app/config` | `behvior_config.json` / `chlor_config.json` / `water_config.json` / `security_config.json` | 改配置/模型路径时挂 |
| `/app/alert_images` | 告警图片输出 | 需要留档时挂 |

### 5. 启动后自检

```bash
# 心跳
curl -s http://127.0.0.1:10235/AI/video/security/heart
# 期望 {"message":"请求成功","statusCode":1}

# 查询配置
curl -s http://127.0.0.1:10235/AI/video/security/queryConfig

# 单图检测（图片需在容器可见路径，如挂载到 /data）
curl -s -X POST http://127.0.0.1:10235/AI/video/security/addUrl \
  -H 'Content-Type: application/json' -d '[{
    "id":"t1","streamUrl":"","image":"/data/water.jpg","algorithmCode":6,
    "objectClassId":[0,1],"polPoints":[],
    "callBackUrl":"http://<宿主机IP>:5000/api/behavior_analysis/v1/result"}]'
# 期望 success:true；命中后回调收到 oriImg/resultImg/statusCode，且 /app/alert_images 落盘

# 视频/RTSP 任务
curl -s -X POST http://127.0.0.1:10235/AI/video/security/addUrl \
  -H 'Content-Type: application/json' -d '[{
    "id":"t2","streamUrl":"rtsp://user:pass@IP:554/...","algorithmCode":0,
    "objectClassId":[0,1,2],"polPoints":[],
    "callBackUrl":"http://<宿主机IP>:5000/api/behavior_analysis/v1/result"}]'

# 停止任务
curl -s -X POST http://127.0.0.1:10235/AI/video/security/stopUrl \
  -H 'Content-Type: application/json' -d '[{"id":"t2"}]'
```

### 6. 常用运维命令

```bash
docker logs -f behavior_analysis_adapt          # 看日志（含 "任务已启动/告警图片已保存"）
docker exec behavior_analysis_adapt ls -t /app/alert_images | head   # 看告警图
docker restart behavior_analysis_adapt          # 换 VideoMAE 模型后需重启才生效
```

### 7. 镜像导出 / 导入（离线部署）

```bash
# 导出
docker save behavior_analysis:adapt | gzip > behavior_analysis_adapt.tar.gz
# 目标机导入
gunzip -c behavior_analysis_adapt.tar.gz | docker load
```

### 8. 本机构建（需要改代码时）

```bash
cd /home/sevnce/lj/project/behavior_analysis
docker build -t behavior_analysis:adapt .
```

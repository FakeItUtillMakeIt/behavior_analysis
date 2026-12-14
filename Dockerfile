# 行为分析服务镜像
# - Python 3.10（boxmot 21 / transformers 5 / scipy 1.15 均要求 >=3.10）
# - torch+cu118：有卡走 CUDA，无卡自动回落 CPU，只需这一个镜像
#     docker build -t behavior_analysis:adapt .
FROM python:3.10-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118
ARG TORCH_VERSION=2.7.1
ARG TORCHVISION_VERSION=0.22.1

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

# 系统库：libgomp1(torch) / glib / opencv 运行所需的小库；ffmpeg 由 opencv wheel 自带
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 libxcb1 libsm6 libxext6 libgl1 tzdata \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

WORKDIR /app

# 1) torch/torchvision（版本与 CUDA 变体由 build-arg 决定）。
#    同一层内卸掉 triton 并清 pyc，避免这 ~600MB 落进镜像。
RUN python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    python -m pip install --no-cache-dir \
        torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
        --index-url ${TORCH_INDEX_URL} && \
    python -m pip uninstall -y -q triton && \
    find /usr/local/lib/python3.10 -name '*.pyc' -delete && \
    find /usr/local/lib/python3.10 -name '__pycache__' -type d -empty -delete

# 2) 其余依赖 + 瘦身 + 自检（全部同一层）：
#    - triton 只给 torch.compile 用，本项目不用
#    - polars / polars-runtime-32 是 ultralytics 的传递依赖，运行期不用
#    - 清 pip 缓存、pyc，避免这些字节进入镜像
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt \
        -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    python -m pip uninstall -y -q triton polars polars-runtime-32 && \
    rm -rf /root/.cache/pip && \
    find /usr/local/lib/python3.10 -name '*.pyc' -delete && \
    find /usr/local/lib/python3.10 -name '__pycache__' -type d -empty -delete && \
    python -c "import flask, cv2, numpy, torch, ultralytics, boxmot, transformers, scipy; \
from boxmot.trackers import OcSort; OcSort(); \
print('deps ok: torch', torch.__version__, 'cuda_available', torch.cuda.is_available())"

# 4) 业务代码
COPY . .
RUN chmod +x /app/start_service.sh

EXPOSE 10235

ENTRYPOINT ["/app/start_service.sh"]

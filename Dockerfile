# 行为分析服务镜像
# - Python 3.10（boxmot 21 / transformers 5 / scipy 1.15 均要求 >=3.10）
# - torch 2.7.1 + cu118：同一镜像在 GPU 机器用 GPU，在无 GPU 机器自动回落 CPU
#   （torch 的 cu118 wheel 自带 CUDA 运行库，无显卡/无驱动时只是 cuda.is_available()=False）
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

# torch/opencv 需要的系统库
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        ffmpeg \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) 先装 torch/torchvision（固定版本与 CUDA 变体，避免 pip 拉到不匹配的默认包）
RUN python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    python -m pip install --no-cache-dir \
        torch==2.7.1+cu118 torchvision==0.22.1+cu118 \
        --index-url https://download.pytorch.org/whl/cu118

# 2) 其余依赖（利用层缓存）
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt \
        -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3) 依赖自检（缺失时构建阶段就失败，而不是运行时才报错）
RUN python -c "import flask, cv2, numpy, torch, ultralytics, boxmot, transformers, scipy; \
from boxmot.trackers import OcSort; OcSort(); \
print('deps ok: torch', torch.__version__, 'cuda_available', torch.cuda.is_available())"

# 4) 业务代码
COPY . .
RUN chmod +x /app/start_service.sh

EXPOSE 10235

ENTRYPOINT ["/app/start_service.sh"]

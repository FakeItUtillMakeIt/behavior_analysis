FROM sevnce-registry.cn-chengdu.cr.aliyuncs.com/sevnce/anomaly:freeze1.1

WORKDIR /app

# ✅ 创建软链接，覆盖旧的 pip
RUN ln -sf /usr/bin/python3.8 /usr/bin/python && \
    ln -sf /usr/bin/python3.8 /usr/bin/python3 && \
    ln -sf /usr/bin/pip3.8 /usr/bin/pip && \
    ln -sf /usr/bin/pip3.8 /usr/bin/pip3

# ✅ 验证
RUN python --version && pip --version

# 设置环境变量
ENV PYTHONPATH="/usr/local/lib/python3.8/dist-packages"
ENV PATH="/usr/local/bin:/usr/bin:/bin"

# ✅ 升级 pip
RUN python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

# ✅ 安装依赖（使用 python -m pip 确保使用正确的 pip）
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# ✅ 验证
RUN python -c "import flask, sklearn, transformers; print('✅ All packages OK')"

COPY . .
RUN chmod +x /app/start_service.sh

EXPOSE 10235

ENTRYPOINT ["/app/start_service.sh"]
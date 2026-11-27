# syntax=docker/dockerfile:1
#
# 单镜像：Intel iGPU 驱动 + OpenVINO GenAI 运行时 + 模型导出工具链。
# 早前拆过 runtime/export 两个 target，实测导出依赖只多 ~340 MB（压缩），
# 换来的却是两个 tag、entrypoint 降级分支和一套 compose 编排，不划算。
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv \
        ca-certificates curl \
        ocl-icd-libopencl1 libze1 clinfo \
    && rm -rf /var/lib/apt/lists/*

# 驱动和 Python 依赖都不固定版本，构建时取当时的最新。代价是层缓存会把"最新"
# 冻在第一次构建那天，所以用这个参数破缓存：值一变，下面的层全部重装。
#   docker build --build-arg DEPS_REFRESH=$(date +%F) .
# CI 传的是当天日期，即每天第一次构建刷新一次。
ARG DEPS_REFRESH=

# Intel iGPU 用户态运行时（NEO OpenCL + Level Zero）。
# Debian 13 不提供 intel-opencl-icd，Ubuntu 自带版本又偏旧，所以直接用 upstream deb。
# NEO_VER=latest 跟最新 release；要退回旧驱动就传具体版本号。
ARG NEO_VER=latest
COPY install_intel_gpu.sh /tmp/
RUN echo "deps refresh: ${DEPS_REFRESH:-<none>}" \
    && NEO_VER="$NEO_VER" bash /tmp/install_intel_gpu.sh \
    && rm /tmp/install_intel_gpu.sh

ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH=$VIRTUAL_ENV/bin:$PATH

# 运行时依赖和导出依赖分成两层：改代码时前一层能命中缓存
COPY requirements-runtime.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -U pip && pip install -U -r /tmp/requirements-runtime.txt
# 两个文件一起传：解析器要同时看到两边的约束，否则导出依赖可能把
# 上一层刚装好的 openvino 三件套挪到互不匹配的版本
COPY requirements-export.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -U -r /tmp/requirements-runtime.txt -r /tmp/requirements-export.txt \
    && pip check \
    && pip freeze | tee /opt/venv/versions.txt

ENV HF_HOME=/models/.hf \
    OV_CACHE=/models/.ovcache \
    MODELS_ROOT=/models \
    PYTHONUNBUFFERED=1
WORKDIR /app

COPY server.py modelmgr.py config.py toolcall.py export_int4.sh docker-entrypoint.sh /app/
COPY web /app/web
RUN chmod +x /app/docker-entrypoint.sh /app/export_int4.sh
EXPOSE 8000

# entrypoint 会先确认模型在不在，不在就自动导出
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]

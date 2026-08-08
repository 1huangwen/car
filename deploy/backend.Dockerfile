FROM python:3.12-slim

ARG PYPI_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

WORKDIR /workspace
RUN sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt /workspace/backend/requirements.txt
RUN pip install --no-cache-dir --index-url ${PYPI_INDEX_URL} -r /workspace/backend/requirements.txt
# ASR is optional in the web demo. Enable with INSTALL_WHISPER=true on a host
# that can reach the PyTorch CPU wheel index; the core service stays lightweight.
ARG INSTALL_WHISPER=false
COPY backend /workspace/backend
COPY integration /workspace/integration
ENV PYTHONPATH=/workspace/backend:/workspace
EXPOSE 8000
CMD ["uvicorn", "integration.app:app", "--host", "0.0.0.0", "--port", "8000"]

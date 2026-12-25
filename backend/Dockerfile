FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    HF_HOME=/app/hf_cache \
    MODEL_ARTIFACTS_DIR=/app/model_artifacts

WORKDIR /app

# Install CPU-only PyTorch wheel first (~175MB, cached across rebuilds)
RUN pip install --no-cache-dir torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com -r requirements.txt
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com "pyarrow==17.0.0" "datasets==3.2.0"

ENV HF_ENDPOINT=https://huggingface.co \
    HF_HUB_DISABLE_XET=1

COPY app ./app
COPY scripts ./scripts

RUN mkdir -p /app/hf_cache /app/model_artifacts

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--loop", "asyncio"]

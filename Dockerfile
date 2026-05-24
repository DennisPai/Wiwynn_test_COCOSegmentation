# ── 第一階段：建置依賴 ────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime AS builder

WORKDIR /build

# 系統依賴（pycocotools 需要 gcc）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 複製依賴檔
COPY requirements.txt .

# 安裝 Python 套件
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── 第二階段：執行環境 ────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime AS runtime

WORKDIR /app

# 執行期系統依賴
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 從 builder 複製已安裝套件
COPY --from=builder /opt/conda/lib/python3.10/site-packages /opt/conda/lib/python3.10/site-packages
COPY --from=builder /opt/conda/bin /opt/conda/bin

# 複製應用程式碼
COPY src/ ./src/
COPY samples/ ./samples/
COPY pyproject.toml .

# 建立必要目錄
RUN mkdir -p outputs reports weights data

# 環境變數預設值
ENV DEVICE=cpu \
    CONFIDENCE_THRESHOLD=0.25 \
    API_PORT=8000 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# 暴露 API 埠
EXPOSE 8000

# 健康檢查
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health').raise_for_status()" \
    || exit 1

# 預設指令：啟動 FastAPI
CMD ["python", "-m", "uvicorn", "src.api.server:app", \
     "--host", "0.0.0.0", "--port", "8000"]

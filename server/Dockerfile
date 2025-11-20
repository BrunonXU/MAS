FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy all contents from the current server directory into the container.
COPY . /app

ENV MODEL_DIR=/app/LLM/Qwen29900/Qwen29900
ENV GNN_ARTIFACTS=/app/GNN/gnn/artifacts
ENV TEXT_MAX_CHARS=4096

EXPOSE 8000

# server.py app = FastAPI(...)
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]

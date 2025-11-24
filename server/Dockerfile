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
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Debian mirror sources via Australia's AARNet
RUN set -eux; \
    . /etc/os-release; \
    echo "Using Debian codename: $VERSION_CODENAME"; \
    echo "deb http://mirror.aarnet.edu.au/debian $VERSION_CODENAME main contrib non-free" > /etc/apt/sources.list; \
    echo "deb http://mirror.aarnet.edu.au/debian $VERSION_CODENAME-updates main contrib non-free" >> /etc/apt/sources.list; \
    echo "deb http://mirror.aarnet.edu.au/debian-security $VERSION_CODENAME-security main contrib non-free" >> /etc/apt/sources.list; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        git \
        build-essential \
        curl; \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt

# First install the CPU version of PyTorch, then install the CPU version of torch-geometric, and finally install the remaining dependencies.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 && \
    pip install --no-cache-dir torch-geometric -f https://data.pyg.org/whl/torch-2.3.1+cpu.html && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy all contents from the current server directory into the container.
COPY . /app

ENV MODEL_DIR=/app/LLM/Qwen29900/Qwen29900
ENV GNN_ARTIFACTS=/app/GNN/gnn/artifacts
ENV TEXT_MAX_CHARS=4096

EXPOSE 8000

# server.py app = FastAPI(...)
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]

# Copy all contents from the current server directory into the container.
COPY . /app

ENV MODEL_DIR=/app/LLM/Qwen29900/Qwen29900
ENV GNN_ARTIFACTS=/app/GNN/gnn/artifacts
ENV TEXT_MAX_CHARS=4096

EXPOSE 8000

# server.py app = FastAPI(...)
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]

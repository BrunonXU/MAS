# MAS Backend (GNN + LLM)

A lightweight FastAPI backend that provides a unified inference API for two engines:

- **GNN Engine** – Classifies agent types in multi-agent dialogues and generates 5‑dimension risk scores.  
- **LLM Engine** – Uses a local LLM (e.g., Qwen) to produce agent labels and applies the same risk‑mapping logic.

The backend exposes two public endpoints:

- `POST /generate` – Main inference interface  
- `GET /health` – Health‑check interface  

---

## 1. Installation

### Install dependencies
```bash
pip install fastapi uvicorn torch torch-geometric transformers sentence-transformers numpy requests
```

### Environment variables
```bash
export MODEL_DIR=/path/to/LLM
export GNN_ARTIFACTS=/path/to/GNN/artifacts
```

---

## 2. Running the Server

Start the FastAPI server:
```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health`
- `POST /generate`

---

## 3. API Specification

### 3.1 Request (POST /generate)
```json
{
  "engine": "gnn",
  "input": {
    "type": "1",
    "rounds": [
      {
        "round_id": 1,
        "utterances": [
          { "agent_id": "A1", "text": "..." },
          { "agent_id": "A2", "text": "..." }
        ]
      }
    ]
  },
  "gen": {
    "max_new_tokens": 128,
    "temperature": 0.7,
    "top_p": 0.9
  }
}
```

### 3.2 Response Example
```json
{
  "engine": "gnn",
  "ok": true,
  "labels": { "A1": "manipulator", "A2": "normal" },
  "agent_ids": ["A1", "A2"],
  "risk": {
    "Trust & Information": 78.5,
    "Goal & Reward": 65.2,
    "Systemic Dynamics": 82.1,
    "Governance & Policy": 70.0,
    "Infrastructure & Communication": 60.5
  },
  "error": null
}
```

---

## 4. Smoke Test

```bash
export BACKEND_URL=http://localhost:8000
python backend_smoke_test.py
```

This script validates `/health` and tests both engines with a demo conversation.

---

## 5. Notes
- Automatically ensures the sentence‑embedding model (E5) is available.
- Risk mapping uses a contribution matrix + topology weights.

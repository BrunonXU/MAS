# MAS 后端（GNN + LLM）

轻量级 FastAPI 后端，为两个引擎提供统一推理 API：

- **GNN 引擎** — 对多 Agent 对话中的 Agent 类型进行分类，并生成 5 维风险评分。  
- **LLM 引擎** — 使用本地 LLM（如 Qwen）生成 Agent 标签，并应用相同的风险映射逻辑。

后端暴露两个公开端点：

- `POST /generate` — 主推理接口  
- `GET /health` — 健康检查接口  

---

## 1. 安装

### 安装依赖
```bash
pip install fastapi uvicorn torch torch-geometric transformers sentence-transformers numpy requests
```

### 环境变量
```bash
export MODEL_DIR=/path/to/LLM
export GNN_ARTIFACTS=/path/to/GNN/artifacts
```

---

## 2. 启动服务

启动 FastAPI 服务器：
```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

端点：
- `GET /health`
- `POST /generate`

---

## 3. API 规范

### 3.1 请求（POST /generate）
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

### 3.2 响应示例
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

## 4. 冒烟测试

```bash
export BACKEND_URL=http://localhost:8000
python backend_smoke_test.py
```

该脚本验证 `/health` 端点，并使用示例对话测试两个引擎。

---

## 5. 说明
- 自动确保句子嵌入模型（E5）可用。
- 风险映射使用贡献矩阵 + 拓扑权重。

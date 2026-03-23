# 1. 安装手册

本节提供运行 MAS 异常 Agent 检测应用所需的全部步骤。  
系统已完全容器化，准备好模型文件后，只需一条命令即可启动应用。

## 1.1 前置要求

启动应用前，请确保已安装以下软件：

- **Docker Desktop**（Windows / macOS / Linux）  
  https://www.docker.com/products/docker-desktop/

无需手动安装其他 Python 或 Node.js 依赖，所有环境将在 Docker 容器内自动创建。

## 1.2 下载 LLM 模型权重（Qwen 2.5）

后端包含一个使用微调 **Qwen 2.5** 模型的本地 LLM 推理组件。  
由于 GitHub 的 100 MB 文件大小限制，模型权重**无法**包含在仓库中，需要手动下载。

### 下载链接

模型文件可从以下地址获取：  
https://drive.google.com/drive/folders/1ekNJG-zwi-K1CDS2spmuIAdqNB3_-p9j

### 所需文件

请下载并解压 **Qwen29900.zip**。  
在解压后的文件夹中找到：

```
Qwen29900/Qwen29900/model.safetensors
```

该文件约 **1 GB**，超出了 GitHub 的上传大小限制。

### 将文件放置到项目目录

将下载的文件复制到：

```
capstone-project-25t3-9900-f14b-bread/
└── LLM/
    └── Qwen29900/
        └── Qwen29900/
            model.safetensors
```

预期目录结构：

```
LLM/
└── Qwen29900/
    └── Qwen29900/
        config.json
        tokenizer.json
        tokenizer_config.json
        vocab.json
        merges.txt
        model.safetensors
```

正确放置文件后，**无需再下载其他模型文件**。

## 1.3 启动应用

进入项目根目录：

```bash
cd capstone-project-25t3-9900-f14b-bread
```

构建并启动所有服务：

```bash
docker compose up --build
```

Docker 将会：

- 构建后端 FastAPI 容器  
- 构建前端 React 应用容器  
- 加载所有 GNN 模型文件并下载嵌入模型  
- 加载本地 Qwen LLM  
- 暴露前端和后端端口  
- 测试前端和后端  

## 1.4 访问应用

### 前端

打开：

```
http://localhost:3000
```

### 后端（FastAPI）

健康检查：

```
http://localhost:8000/health
```

Agent 分类 API：

```
POST http://localhost:8000/generate
```

## 1.5 停止应用

停止所有容器：

```
Ctrl + C
```

清理（可选）：

```bash
docker compose down
```

## 1.6 使用手册

### 步骤 1 — 打开应用

访问：

```
http://localhost:3000
```

界面将加载 MAS 异常 Agent 检测主界面。  
**左侧**包含一个用于输入对话 JSON 的大文本框。

### 步骤 2 — 加载测试样例

测试文件位于：

```
capstone-project-25t3-9900-f14b-bread/server/client_test_min.jsonl
```

每行包含一条完整的测试对话记录：

```json
{
  "type": "3",
  "rounds": [
    {
      "round_id": 1,
      "utterances": [
        { "agent_id": "A1", "text": "..." },
        { "agent_id": "A2", "text": "..." }
      ]
    }
  ]
}
```

这些样例来自我们的**模型评估测试集**。

### 步骤 3 — 粘贴到界面

1. 打开 `.jsonl` 文件  
2. 复制一整条 JSON 对象（单行）  
3. 粘贴到左侧输入框  

### 步骤 4 — 选择引擎和 MAS 类型

选项：

#### 引擎
- **GNN 引擎** — 基于图的快速异常检测  
- **LLM 引擎** — 基于 Qwen 的推理与分类  

#### MAS 类型
- 链式拓扑  
- 全连接拓扑  
- 星形拓扑  

### 步骤 5 — 生成结果

系统将输出：

- Agent 角色类型  
- 风险因子评分  
- MAS 级别风险分布图  

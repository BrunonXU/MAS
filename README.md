# 1. Installation Manual

This section provides all the steps required to run our MAS Abnormal-Agent Detection application.  
Our system is fully dockerised, and the application can be launched with a single command once all model files are prepared.

## 1.1 Prerequisites

Before starting the application, ensure the following are installed on your machine:

- **Docker Desktop** (Windows / macOS / Linux)  
  https://www.docker.com/products/docker-desktop/

No other Python or Node.js dependencies need to be installed manually, as all environments will be created inside Docker containers.

## 1.2 Download Required LLM Model Weights (Qwen 2.5)

Our backend includes a local LLM inference component using a fine-tuned **Qwen 2.5** model.  
Due to GitHub’s 100 MB file size limit, the model weights **cannot** be included in the repository and must be downloaded manually.

### Download link

Model files are available at:  
https://drive.google.com/drive/folders/1ekNJG-zwi-K1CDS2spmuIAdqNB3_-p9j

### Required file

Please download and extract **Qwen29900.zip**.  
Inside the extracted folder, locate:

```
Qwen29900/Qwen29900/model.safetensors
```

This file is approximately **1 GB**, which exceeds GitHub’s upload size limit.

### Place the file in the project directory

Copy the downloaded file into:

```
capstone-project-25t3-9900-f14b-bread/
└── LLM/
    └── Qwen29900/
        └── Qwen29900/
            model.safetensors
```

Expected structure:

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

After placing the file correctly, **no further model downloads are required**.

## 1.3 Starting the Application

Navigate to the project root:

```bash
cd capstone-project-25t3-9900-f14b-bread
```

Build and start all services:

```bash
docker compose up --build
```

Docker will:

- Build the backend FastAPI container  
- Build the frontend React app container  
- Load all GNN model artifacts and download the embedder  
- Load the local Qwen LLM  
- Expose the frontend and backend ports  
- Test the front-end and back-end  

## 1.4 Accessing the Application

### Frontend

Open:

```
http://localhost:3000
```

### Backend (FastAPI)

Health check:

```
http://localhost:8000/health
```

Agent classification API:

```
POST http://localhost:8000/generate
```

## 1.5 Stopping the Application

Stop all containers:

```
Ctrl + C
```

Cleanup (optional):

```bash
docker compose down
```

## 1.6 User Manual

### Step 1 — Open the Application

Navigate to:

```
http://localhost:3000
```

The UI will load the main MAS Abnormal-Agent Detection interface.  
The **left side** contains a large text input box for dialogue JSON.

### Step 2 — Load a Test Example

Test files are located at:

```
capstone-project-25t3-9900-f14b-bread/server/client_test_min.jsonl
```

Each line contains a complete test conversation entry:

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

These examples come from our **model evaluation test set**.

### Step 3 — Copy Into UI

1. Open the `.jsonl` file  
2. Copy one entire JSON object (single line)  
3. Paste into the left input box  

### Step 4 — Choose Engine & MAS Type

Options:

#### Engines
- **GNN Engine** — fast graph-based anomaly detection  
- **LLM Engine** — Qwen-based reasoning and classification  

#### MAS Types
- Chain  
- Fully Connected  
- Star  

### Step 5 — Generate Results

The system will output:

- Agent archetypes  
- Risk factor scores  
- MAS-level heatmap  


```markdown
# 1. Installation Manual

This section provides all the steps required to run our MAS Abnormal-Agent Detection application.  
Our system is fully dockerised, and the application can be launched with a single command once all model files are prepared.

---

## 1.1 Prerequisites

Before starting the application, ensure the following are installed on your machine:

- **Docker Desktop** (Windows / macOS / Linux)  
  https://www.docker.com/products/docker-desktop/

No other Python or Node.js dependencies need to be installed manually, as all environments will be created inside Docker containers.

---

## 1.2 Download Required LLM Model Weights (Qwen 2.5)

Our backend includes a local LLM inference component using a fine-tuned **Qwen 2.5** model.  
Due to GitHub’s 100 MB file size limit, the model weights **cannot** be included in the repository and must be downloaded manually.

### **Download link**
Model files are available at:  
https://drive.google.com/drive/folders/1ekNJG-zwi-K1CDS2spmuIAdqNB3_-p9j

### **Required file**

Please download and extract **Qwen29900.zip**.  
Inside the extracted folder, locate:

```

Qwen29900/Qwen29900/model.safetensors

```

This file is approximately **1 GB**, which exceeds GitHub’s upload size limit.

### **Place the file in the project directory**

Copy the downloaded file into:

```

capstone-project-25t3-9900-f14b-bread/
└── LLM/
└── Qwen29900/
└── Qwen29900/
model.safetensors   ← (Copy this file here)

```

The expected structure should look like:

```

LLM/
└── Qwen29900/
└── Qwen29900/
config.json
tokenizer.json
tokenizer_config.json
vocab.json
merges.txt
model.safetensors     ✓ (must be manually downloaded)
...

````

After the file is placed correctly, **no further model downloads are needed**.

---

## 1.3 Starting the Application

Once the LLM model file is in place, starting the system is simple.

### **Step 1 — Navigate to the project root**

```bash
cd capstone-project-25t3-9900-f14b-bread
````

### **Step 2 — Build and start all services**

```bash
docker compose up --build
```

Docker will:

* Build the backend FastAPI container
* Build the frontend React app container
* Load all GNN model artifacts and download the embedder
* Load the local Qwen LLM
* Expose the frontend and backend ports
* Test the front-end and back-end

---

## 1.4 Accessing the Application

After Docker finishes starting all services:

### **Frontend**

The user interface is available at:

```
http://localhost:3000
```

### **Backend (FastAPI)**

Health check endpoint:

```
http://localhost:8000/health
```

Primary API (agent classification):

```
POST http://localhost:8000/generate
```

---

## 1.5 Stopping the Application

To stop all running containers:

```
Ctrl + C
```

Optional cleanup:

```bash
docker compose down
```

---

## 1.6 User Manual

This section describes how to interact with the system from the graphical frontend interface.

---

### **Step 1 — Open the Application**

Navigate to:

```
http://localhost:3000
```

The main interface of the MAS Abnormal-Agent Detection system will appear.
The **left-hand side** of the UI contains a large text input panel for dialogue data.

---

### **Step 2 — Load a Test Example**

To help users test the system quickly, we provide sample conversation inputs located at:

```
capstone-project-25t3-9900-f14b-bread/server/client_test_min.jsonl
```

These samples are MAS conversation snippets extracted from our model evaluation **test set**.

Each line in the `.jsonl` file contains one test conversation, encoded in the required format:

```json
{
  "type": "3",
  "rounds": [
    {
      "round_id": 1,
      "utterances": [
        {"agent_id": "A1", "text": "..."},
        {"agent_id": "A2", "text": "..."}
      ]
    }
  ]
}
```

---

### **Step 3 — Copy a Test Case into the UI**

1. Open `client_test_min.jsonl` in any text editor
2. Copy **one complete JSON object** (a single line)
3. Paste it directly into the left input box of the frontend

The system will automatically parse:

* Agent IDs
* Message rounds
* Dialogue text

And prepare the data for inference.

---

### **Step 4 — Choose an Inference Engine and MAS Type**

On the right-hand side of the UI, you can choose:

* **GNN Engine**
  Fast structural inference using graph neural networks

* **LLM Engine**
  Qwen-based dialogue understanding and classification

* **MAS Type (Topology)**

  * Chain Network
  * Fully Connected
  * Star Topology

---

### **Step 5 — Generate Results**

Click **Generate**.

The system will:

* Classify each agent into one of the five archetypes:
  **Normal, Manipulator, Deceiver, Infiltrator, Covert**
* Compute MAS-level risk factor scores
* Display per-agent labels and the aggregated MAS risk heatmap

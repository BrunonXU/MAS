# Baseline & GNN Models

This directory contains all model-related components used in our MAS Abnormal-Agent Detection project. It includes the baseline model, the enhanced GNN model, and the embedding modules required for GNN inference. Below is an overview of each folder.

---

## 📁 `baseline/`

This folder contains the **baseline GNN (Graph Neural Network) model**, which serves as the initial reference system before introducing graph-based enhancements.

- Includes preliminary model architectures.
- All **training and evaluation code** is provided in the Jupyter notebook (`.ipynb`) files within this folder.
- Used for comparison against the improved GNN model.

---

## 📁 `gnn/`

This folder contains our **enhanced GNN model**, which is the main classifier used in the final system.

- Implements graph-based anomaly detection for multi-agent systems.
- Includes **training notebooks**, evaluation scripts, and ablation experiments.
- The directory `gnn/artifacts/` stores the **trained GNN model files**, including:
  - Model checkpoints  
  - Configuration files  
  - Any supplementary files generated during training  

These artifacts are loaded by the backend server for inference.

Both `baseline/` and `gnn/` contain full **training and evaluation notebooks**, enabling complete reproduction of our model development process.  
All trained models required at inference time are stored inside **`gnn/artifacts/`** and **`baseline/artifacts/`**.

## 📁 `embedder/`

This folder contains the **embedding models** required by the GNN classifier.

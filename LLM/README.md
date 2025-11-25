| File/Folder          | Purpose |
|----------------------|---------|
| `Qwen29900/`         | Stores LLM model files (must manually add `model.safetensors`) |
| `eval/`              | Evaluation reports and metrics |
| `mas.yaml`           | MAS generation & configuration |
| `mas_train.json`     | Training dataset |
| `mas_test.json`      | Testing dataset |

---

Please ensure required model weights are correctly placed before running the application.

`model.safetensors` cannot be uploaded to GitHub because it exceeds the 100 MB file size limit.

### 📥 Download link for the model  
Model weights are available at:

https://drive.google.com/drive/folders/1ekNJG-zwi-K1CDS2spmuIAdqNB3_-p9j

After downloading, place `model.safetensors` into:

capstone-project-25t3-9900-f14b-bread/LLM/Qwen29900/Qwen29900/

| Class        | Precision | Recall | F1-Score |
|--------------|-----------|--------|----------|
| Infiltrator  | 0.975     | 0.985  | 0.980    |
| Normal       | 0.992     | 0.993  | 0.992    |
| Manipulator  | 0.985     | 0.981  | 0.983    |
| Covert       | 0.978     | 0.975  | 0.976    |
| Deceiver     | 0.989     | 0.978  | 0.983    |
| **Mean**     | **0.9838**| **0.9824** | **0.9828** |

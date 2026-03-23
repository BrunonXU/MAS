| 文件/文件夹 | 用途 |
|---|---|
| `Qwen29900/` | 存储 LLM 模型文件（需手动添加 `model.safetensors`） |
| `eval/` | 评估报告与指标 |
| `mas.yaml` | MAS 生成与配置 |
| `mas_train.json` | 训练数据集 |
| `mas_test.json` | 测试数据集 |

---

运行应用前，请确保模型权重已正确放置。

`model.safetensors` 因超出 100 MB 文件大小限制，无法上传至 GitHub。

### 📥 模型下载链接  
模型权重可从以下地址获取：

https://drive.google.com/drive/folders/1ekNJG-zwi-K1CDS2spmuIAdqNB3_-p9j

下载后，将 `model.safetensors` 放入：

capstone-project-25t3-9900-f14b-bread/LLM/Qwen29900/Qwen29900/

| 类别 | 精确率 | 召回率 | F1 值 |
|---|---|---|---|
| 渗透者 (Infiltrator) | 0.975 | 0.985 | 0.980 |
| 正常 (Normal) | 0.992 | 0.993 | 0.992 |
| 操纵者 (Manipulator) | 0.985 | 0.981 | 0.983 |
| 隐蔽者 (Covert) | 0.978 | 0.975 | 0.976 |
| 欺骗者 (Deceiver) | 0.989 | 0.978 | 0.983 |
| **均值** | **0.9838** | **0.9824** | **0.9828** |

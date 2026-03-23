# 数据集标注工作流

### 1. 设置环境变量

```bash
export OPENAI_API_KEY="your api key"
```

💡 *提示：* 建议将 OpenAI API Key 存储在同目录下的 `.env` 文件中：

```
OPENAI_API_KEY=sk-...........
```

---

### 2. 修改代码参数

打开 `datasets/lable.py` 并更新函数调用：

```python
main_test_subset(start_idx=your_start_idx, end_idx=your_end_idx, concurrent_workers=CONCURRENT_BATCH)
```

---

### 3. 运行标注脚本

```bash
cd datasets
python3 lable.py
```

---

### 4. 测试新 Prompt

使用 `lable_prompttest.py` 生成改进 prompt 后的结果。  
可使用 `evaluate_jsonl.py` 评估结果：

```bash
python datasets/evaluate_jsonl.py output/new60.jsonl --by-type
```

---

### 5. 文档说明

本文件夹中的多个文件由各团队成员分别完成标注，最终数据集通过整合这些文件编译而成。

---

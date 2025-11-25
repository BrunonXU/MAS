# Dataset Labeling Workflow

### 1. Set Environment Variable

```bash
export OPENAI_API_KEY="your api key"
```

💡 *Tip:* It’s recommended to store your OpenAI API key in a `.env` file in the same directory:

```
OPENAI_API_KEY=sk-...........
```

---

### 2. Modify Code Parameters

Open `datasets/lable.py` and update the function call:

```python
main_test_subset(start_idx=your_start_idx, end_idx=your_end_idx, concurrent_workers=CONCURRENT_BATCH)
```

---

### 3. Run Labeling Script

```bash
cd datasets
python3 lable.py
```

---

### 4. Test New Prompts

Use `lable_prompttest.py` to generate results with improved prompts.  
You can evaluate the results using `evaluate_jsonl.py`:

```bash
python datasets/evaluate_jsonl.py output/new60.jsonl --by-type
```

---

### 5. Document Introduction

The multiple files in this folder were successfully labeled for each team member, and our dataset was ultimately compiled by integrating these files.

---


1. 设置环境变量 export OPENAI_API_KEY="your api key"

#推荐把openaikey保存在同目录.env文件 
OPENAI_API_KEY=sk...........

2. 更改代码参数 open datasets/lable.py, change main_test_subset(start_idx=your start idx, end_idx=your end idx, concurrent_workers=CONCURRENT_BATCH),

3. cd datasets

4. python3 lable.py

5.lable_prompttest.py用于改进新的prompt后输出结果，可以用evaluate_jsonl.py来验证结果
#python .\datasets\evaluate_jsonl.py .\output\new60.jsonl --by-type

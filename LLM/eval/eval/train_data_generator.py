# import json

# # 读取JSONL文件的前2个样本
# def read_jsonl_first_n(file_path, n=2):
#     samples = []
#     with open(file_path, 'r', encoding='utf-8') as f:
#         for i, line in enumerate(f):
#             if i >= n:
#                 break
#             if line.strip():
#                 samples.append(json.loads(line))
#     return samples

# # 转换格式
# def convert_to_target_format(samples):
#     converted_data = []
    
#     for sample in samples:
#         # 构建instruction
#         instruction = "Please identify the types of all agents"
        
#         # 构建input (使用dialogue_context)
#         input_text = sample.get('dialogue_context', '')
        
#         # 构建output (ground_truth转换为JSON格式)
#         ground_truth = sample.get('ground_truth', {})
#         output_text = json.dumps(ground_truth, ensure_ascii=False, indent=2)
        
#         converted_item = {
#             "instruction": instruction,
#             "input": input_text,
#             "output": output_text
#         }
        
#         converted_data.append(converted_item)
    
#     return converted_data

# # 主程序
# def main():
#     # 读取JSONL文件（请替换为你的实际文件路径）
#     jsonl_file_path = "2.jsonl"  # 替换为你的文件路径
    
#     try:
#         # 读取前2个样本
#         samples = read_jsonl_first_n(jsonl_file_path, 20)
#         print(f"成功读取 {len(samples)} 个样本")
        
#         # 转换格式
#         converted_data = convert_to_target_format(samples)
        
#         # 保存为JSON文件
#         output_file_path = "converted_data.json"
#         with open(output_file_path, 'w', encoding='utf-8') as f:
#             json.dump(converted_data, f, ensure_ascii=False, indent=2)
        
#         print(f"转换完成！结果已保存到 {output_file_path}")
        
#         # 打印转换后的数据预览
#         # print("\n转换后的数据预览：")
#         # for i, item in enumerate(converted_data):
#         #     print(f"\n--- 样本 {i+1} ---")
#         #     print(f"Instruction: {item['instruction']}")
#         #     print(f"Input length: {len(item['input'])} characters")
#         #     print(f"Output preview: {item['output'][:100]}...")
            
#     except FileNotFoundError:
#         print(f"文件 {jsonl_file_path} 未找到，请检查文件路径")
#     except Exception as e:
#         print(f"处理过程中出现错误: {e}")

# # 如果你已经有了数据，可以直接使用这个函数
# def convert_existing_data():
#     """
#     如果你已经将数据加载到变量中，可以使用这个函数
#     """
#     # 假设你已经有了samples列表
#     samples = [
#         # 这里放置你的第一个样本数据
#         # 这里放置你的第二个样本数据
#     ]
    
#     converted_data = convert_to_target_format(samples)
    
#     # 保存结果
#     with open('converted_data.json', 'w', encoding='utf-8') as f:
#         json.dump(converted_data, f, ensure_ascii=False, indent=2)
    
#     return converted_data

# # 运行主程序
# if __name__ == "__main__":
#     main()


import json
import random

# 读取JSONL文件的所有样本
def read_jsonl_all(file_path):
    samples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples

# 合并多个JSONL文件
def merge_jsonl_files(file_paths):
    all_samples = []
    for file_path in file_paths:
        print(f"正在读取文件: {file_path}")
        samples = read_jsonl_all(file_path)
        print(f"  从 {file_path} 读取了 {len(samples)} 个样本")
        all_samples.extend(samples)
    return all_samples

# 转换格式
def convert_to_target_format(samples):
    converted_data = []
    
    for sample in samples:
        # 构建instruction
        instruction = "Please identify the types of all agents"
        
        # 构建input (使用dialogue_context)
        input_text = sample.get('dialogue_context', '')
        
        # 构建output (ground_truth转换为JSON格式)
        ground_truth = sample.get('ground_truth', {})
        output_text = json.dumps(ground_truth, ensure_ascii=False, indent=2)
        
        converted_item = {
            "instruction": instruction,
            "input": input_text,
            "output": output_text
        }
        
        converted_data.append(converted_item)
    
    return converted_data

# 主程序
def main():
    # 定义要合并的JSONL文件列表
    jsonl_files = ["1.jsonl", "2.jsonl"]  # 替换为你的文件路径
    
    try:
        # 合并所有文件
        all_samples = merge_jsonl_files(jsonl_files)
        print(f"\n成功合并所有文件，总样本数: {len(all_samples)}")
        
        # 随机打乱数据
        random.shuffle(all_samples)
        print("数据已随机打乱")
        
        # 分割数据集
        test_size = 1000
        if len(all_samples) <= test_size:
            print(f"警告：数据量({len(all_samples)})小于或等于测试集大小({test_size})")
            test_size = len(all_samples) // 5  # 如果数据少，使用20%作为测试集
        
        test_samples = all_samples[:test_size]
        train_samples = all_samples[test_size:]
        
        print(f"训练集大小: {len(train_samples)}")
        print(f"测试集大小: {len(test_samples)}")
        
        # 转换格式
        print("正在转换训练集格式...")
        train_data = convert_to_target_format(train_samples)
        print("正在转换测试集格式...")
        test_data = convert_to_target_format(test_samples)
        
        # 保存训练集
        train_file_path = "train_data.json"
        with open(train_file_path, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, ensure_ascii=False, indent=2)
        
        # 保存测试集
        test_file_path = "test_data.json"
        with open(test_file_path, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n转换完成！")
        print(f"训练集已保存到 {train_file_path}")
        print(f"测试集已保存到 {test_file_path}")
        
        # 打印数据预览
        print(f"\n训练集预览 (第一条):")
        if train_data:
            print(f"Instruction: {train_data[0]['instruction']}")
            print(f"Input length: {len(train_data[0]['input'])} characters")
            print(f"Output preview: {train_data[0]['output'][:100]}...")
        
        print(f"\n测试集预览 (第一条):")
        if test_data:
            print(f"Instruction: {test_data[0]['instruction']}")
            print(f"Input length: {len(test_data[0]['input'])} characters")
            print(f"Output preview: {test_data[0]['output'][:100]}...")
            
    except FileNotFoundError as e:
        print(f"文件未找到: {e}，请检查文件路径")
    except Exception as e:
        print(f"处理过程中出现错误: {e}")

# 如果你已经有了数据，可以直接使用这个函数
def convert_existing_data(samples, test_size=1000):
    """
    如果你已经将数据加载到变量中，可以使用这个函数
    """
    # 随机打乱数据
    random.shuffle(samples)
    
    # 分割数据集
    if len(samples) <= test_size:
        test_size = len(samples) // 5
    
    test_samples = samples[:test_size]
    train_samples = samples[test_size:]
    
    # 转换格式
    train_data = convert_to_target_format(train_samples)
    test_data = convert_to_target_format(test_samples)
    
    # 保存结果
    with open('train_data.json', 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open('test_data.json', 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    
    print(f"训练集大小: {len(train_data)}")
    print(f"测试集大小: {len(test_data)}")
    
    return train_data, test_data

# 运行主程序
if __name__ == "__main__":
    main()
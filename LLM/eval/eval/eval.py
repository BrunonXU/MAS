import json
from collections import defaultdict

def simple_evaluation(file_path):
    """简化版评测"""
    predictions = []
    ground_truths = []
    
    # 加载数据
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                try:
                    pred = json.loads(parts[0])
                    gt = json.loads(parts[1])
                    predictions.append(pred)
                    ground_truths.append(gt)
                except:
                    continue
    
    # 统计每个类别的 TP, FP, FN
    stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    
    for pred, gt in zip(predictions, ground_truths):
        all_agents = set(pred.keys()) | set(gt.keys())
        
        for agent_id in all_agents:
            pred_label = pred.get(agent_id, 'unknown')
            gt_label = gt.get(agent_id, 'unknown')
            
            if pred_label == gt_label:
                stats[pred_label]['tp'] += 1
            else:
                stats[pred_label]['fp'] += 1
                stats[gt_label]['fn'] += 1
    
    # 计算指标
    print("类别\t精确率\t召回率\tF1分数\t支持度")
    print("-" * 50)
    
    for label, data in stats.items():
        tp, fp, fn = data['tp'], data['fp'], data['fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = tp + fn
        
        print(f"{label}\t{precision:.4f}\t{recall:.4f}\t{f1:.4f}\t{support}")

# 运行简化版
simple_evaluation("results.txt")
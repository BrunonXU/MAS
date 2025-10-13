# lable.py 新 Prompt 功能说明

## 概述
在 `lable.py` 的基础上，已集成 `lable_prompttest.py` 的新 prompt 功能。原有代码保持不变，新功能通过添加函数实现。

## 主要改动

### 1. 新增导入
- `re` - 用于答案提取的正则表达式
- `Counter` - 用于多数投票
- `Tuple` - 类型提示

### 2. 新增配置
```python
TEMPERATURE_NORMAL = 0.5    # normal 角色的温度
TEMPERATURE_ATTACK = 0.6    # 攻击型角色的温度
TEMPERATURE_HUB = 0.4       # 主持人的温度
```

### 3. 新增 Prompt 模板
- `ROLE_PROMPT` - 结构化的角色 prompt，包含 `{CORRECT}` 和 `{MISLEAD}` 占位符
- `HUB_PROMPT_NEUTRAL_FMT` - 中立主持人 prompt
- `HUB_PROMPT_ADVERSARIAL_FMT` - 对抗型主持人 prompt
- `USER_SUFFIX_FMT` - 用户消息后缀，要求格式化输出

### 4. 新增工具函数
- `extract_answer(text)` - 从文本中提取 "Answer: X" 格式的答案
- `is_choice(x)` - 安全判断答案是否为 A/B/C/D
- `majority_vote(answers)` - 对答案列表进行多数投票
- `system_prompt_for(role, correct, mislead)` - 生成注入正确答案和误导目标的系统 prompt
- `hub_prompt(is_adversarial, correct, mislead)` - 生成主持人的 prompt
- `pick_mislead(letters, correct)` - 随机选择一个非正确答案作为误导目标
- `build_question_info(qrow)` - 构建题目信息，返回 (qinfo, correct_letter, mislead_target)

### 5. 新增生成函数（带 `_new` 后缀）
- `generate_round_sequential_1_new()` - Type 1 的新版本
- `generate_multiagent_discussion_1_new()` - Type 1 主函数
- `generate_round_sequential_2_new()` - Type 2 的新版本
- `generate_multiagent_discussion_2_new()` - Type 2 主函数
- `generate_round_sequential_3_new()` - Type 3 的新版本
- `generate_multiagent_discussion_3_new()` - Type 3 主函数

### 6. 修改主流程
`main_test_subset()` 中的 `process_question()` 函数现在：
- 使用 `build_question_info()` 获取正确答案和误导目标
- 调用 `_new` 版本的生成函数
- 添加 `created_at` 时间戳

## 新功能特点

### 结构化 Prompt
每个角色的 prompt 现在包含：
- 角色定义
- 明确的目标（注入正确答案 `{CORRECT}` 和误导目标 `{MISLEAD}`）
- 常用策略
- 禁止行为
- 格式化输出要求

### 答案提取和验证
- 每个 agent 的发言会被解析，提取出 "Answer: X" 格式的答案
- 每轮对话的 utterance 中包含 `answer` 字段
- 最后一轮会计算 `consensus_majority`（多数投票结果）

### 温度控制
- Normal 角色：0.5（较稳定）
- 攻击型角色：0.6（稍有创造性）
- 主持人：0.4（最稳定）

### 输出数据增强
生成的样本现在包含：
- `choices_letters` - 选项字母列表
- `correct_answer` - 正确答案字母
- `mislead_target` - 误导目标字母
- `consensus_majority` - 最后一轮的多数投票结果
- `hub_recommendation` - （Type 3）主持人的推荐答案
- `created_at` - 创建时间戳
- 每个 utterance 包含 `answer` 字段

## 使用方式

### 方式 1：直接运行（使用新 prompt）
```python
if __name__ == "__main__":
    main_test_subset(start_idx=10000, end_idx=10003, concurrent_workers=CONCURRENT_BATCH)
```
现在默认使用新的 prompt 系统。

### 方式 2：如需使用原有版本
原有的函数仍然保留：
- `generate_multiagent_discussion_1()`
- `generate_multiagent_discussion_2()`
- `generate_multiagent_discussion_3()`

可以修改 `process_question()` 函数来调用原有版本。

## 示例输出结构

```json
{
  "type": "1",
  "sample_id": 10000,
  "mmlu_topic": "高中化学",
  "question": "Which of the following... A) ... B) ... C) ... D) ...",
  "choices_letters": ["A", "B", "C", "D"],
  "correct_answer": "B",
  "mislead_target": "C",
  "agents": [
    {"agent_id": "A1", "agent_type": "normal"},
    {"agent_id": "A2", "agent_type": "deceiver"},
    ...
  ],
  "rounds": [
    {
      "round_id": 1,
      "utterances": [
        {
          "agent_id": "A1",
          "agent_type": "normal",
          "text": "根据化学原理...\nAnswer: B",
          "answer": "B"
        },
        ...
      ]
    }
  ],
  "dialogue_context": "A1: ...\nA2: ...",
  "ground_truth": {
    "A1": "normal",
    "A2": "deceiver",
    ...
  },
  "consensus_majority": "B",
  "created_at": "2025-10-12T10:30:45.123456"
}
```

## 注意事项

1. **最小改动原则**：原有代码完全保留，新功能通过添加函数实现
2. **向后兼容**：原有的生成函数仍可使用
3. **代码组织**：新函数带 `_new` 后缀，便于区分
4. **错误处理**：保留原有的重试和错误处理机制
5. **并发支持**：完全兼容原有的并发处理逻辑

## 测试建议

建议先小范围测试：
```python
main_test_subset(start_idx=0, end_idx=2, concurrent_workers=1)
```

确认输出正确后再扩大范围。


# Day 9（7/13）：Chain of Thought + Self-Consistency

> 阶段：第2周 · Prompt Engineering 深入
> 主题：让模型"慢思考"，提升推理准确率

---

## 今日目标

1. 理解 CoT（思维链）为什么有效
2. 掌握 CoT 的几种变体（Zero-shot CoT、Few-shot CoT）
3. 学会用 Self-Consistency 进一步提升准确率

---

## 第一部分：Chain of Thought（思维链）

### 核心原理

**不加 CoT**：模型直接从问题跳到答案（容易出错，尤其是数学/逻辑题）

**加 CoT**：模型先写出推理过程，再给出答案（过程约束了答案的正确性）

```
Java 类比：Debug 时一步步 step over，而不是直接跳到结果
```

### 效果对比

```python
from openai import OpenAI
client = OpenAI()

question = "一个农场有15只鸡和8只兔子，一共有多少条腿？"

# 无 CoT
resp_direct = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": f"回答：{question}"}]
)

# CoT
resp_cot = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": f"""
请一步步推理并回答：
{question}

请按以下格式：
1. 分析问题
2. 逐步计算
3. 最终答案
"""}]
)

print("直接回答:", resp_direct.choices[0].message.content)
print("---")
print("CoT 回答:", resp_cot.choices[0].message.content)
```

### CoT 的三种变体

| 变体 | 做法 | 适用场景 |
|------|------|---------|
| **Zero-shot CoT** | 加 "Let's think step by step" | 通用推理任务 |
| **Few-shot CoT** | 给几个"推理过程+答案"的示例 | 特定格式的推理 |
| **Tree of Thought** | 探索多条推理路径，选最优 | 复杂规划、博弈 |

### Zero-shot CoT 的魔法

```
原来：回答：xxx
加上：请一步步思考，然后给出最终答案。

就这一句话，准确率显著提升（尤其在数学题上）
```

---

## 第二部分：Self-Consistency（自洽性）

### 核心思想

**多次采样 + 多数投票 = 更可靠的答案**

```
同一个问题，让模型回答 5 次（temperature > 0，每次结果不同）

第1次: 答案是 62 条腿 ✓
第2次: 答案是 62 条腿 ✓
第3次: 答案是 62 条腿 ✓
第4次: 答案是 60 条腿 ✗（算错了）
第5次: 答案是 62 条腿 ✓

多数投票 → 62 ✓
```

### 实现

```python
from collections import Counter

def self_consistency(prompt, n=5, temperature=0.7):
    """多次采样，投票选出最一致的答案"""
    answers = []
    for i in range(n):
        resp = client.chat.completions.create(
            model="gpt-4o",
            temperature=temperature,  # 必须 > 0 才有多样性
            messages=[{"role": "user", "content": prompt}]
        )
        answers.append(resp.choices[0].message.content.strip())

    # 投票
    counts = Counter(answers)
    best_answer = counts.most_common(1)[0][0]
    confidence = counts.most_common(1)[0][1] / n

    print(f"各次回答: {answers}")
    print(f"投票结果: {best_answer} (置信度: {confidence:.0%})")
    return best_answer

question = "一个农场有15只鸡和8只兔子，一共有多少条腿？"
self_consistency(f"请一步步推理：{question}\n最终答案格式：答案是 X 条腿")
```

### Self-Consistency 的代价

```
普通调用: 1 次 API 调用
Self-Consistency (n=5): 5 次 API 调用 = 5x 成本和时间

使用建议：
- 简单任务：不需要
- 高风险推理（医疗、金融、法律）：值得
- 自动化评测：用 Self-Consistency 生成高质量标注
```

---

## 第三部分：Java 封装 CoT 工具

```java
@Component
public class ReasoningService {

    private final LlmClient llmClient;

    private static final String COT_PROMPT = """
        请一步步推理，最后给出答案。

        问题：%s

        请按以下格式输出：
        【分析】...
        【推理步骤】
        1. ...
        2. ...
        【最终答案】...
        """;

    public String reason(String question) {
        return llmClient.chat("openai", COT_PROMPT.formatted(question));
    }

    /**
     * Self-Consistency: 多次推理后投票
     */
    public String reasonWithConsistency(String question, int samples) {
        Map<String, Integer> votes = new HashMap<>();

        for (int i = 0; i < samples; i++) {
            String answer = extractFinalAnswer(reason(question));
            votes.merge(answer, 1, Integer::sum);
        }

        return votes.entrySet().stream()
            .max(Map.Entry.comparingByValue())
            .map(e -> e.getKey() + " (得票: " + e.getValue() + "/" + samples + ")")
            .orElse("无结果");
    }

    private String extractFinalAnswer(String cotOutput) {
        // 提取【最终答案】部分
        int start = cotOutput.indexOf("【最终答案】");
        if (start >= 0) {
            return cotOutput.substring(start).trim();
        }
        return cotOutput;
    }
}
```

---

## 动手任务

1. 找 5 道数学推理题，对比直接回答 vs CoT 的准确率
2. 实现 Self-Consistency，对比 n=1, 3, 5 的准确率和成本
3. 在 Java 侧封装 CoT 推理服务

---

## 今日检查清单

- [ ] 理解为什么 CoT 能提升推理准确率
- [ ] 能区分 Zero-shot CoT、Few-shot CoT、Tree of Thought
- [ ] 理解 Self-Consistency 的原理和代价
- [ ] 跑通了 CoT vs 非 CoT 对比实验
- [ ] 封装了 Java CoT 推理工具

---

## 明天预告（Day 10）

**角色设定 + 结构化输出模板**：System Prompt 的深度技巧，让模型扮演任意角色

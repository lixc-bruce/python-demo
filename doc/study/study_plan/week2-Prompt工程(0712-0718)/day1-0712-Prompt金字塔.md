# Day 8（7/12）：Prompt Engineering 金字塔

> 阶段：第2周 · Prompt Engineering 深入
> 主题：系统理解 Prompt 技术的分层体系

---

## 今日目标

1. 理解 Prompt 工程的 5 层金字塔
2. 掌握零样本 vs 少样本 Prompt 的适用场景
3. 学会写高质量的结构化指令

---

## 第一部分：Prompt 工程金字塔

```
L5: 自动化优化（DSPy / 自动搜索最优 Prompt）
    ↑
L4: 多步推理编排（Chain/Graph/Tree of Thought）
    ↑
L3: Few-shot + 角色设定 + 格式约束
    ↑
L2: 结构化指令（角色、任务、格式、约束）
    ↑
L1: 零样本直接提问（基础但不可靠）
```

**原则**：能用 L1 的不上 L2，能用 L2 的不上 L3——简单有效优于复杂炫技。

---

## 第二部分：L1 → L2 的跃迁

### L1：零样本（Zero-shot）

```
Prompt: "分类这段话的情感"

问题：模型不知道你想要什么格式，可能返回一句话、一段分析、或随便几个词。
```

### L2：结构化指令

**四要素模板**：

```markdown
## 角色（Role）
你是一个专业的文本情感分析专家。

## 任务（Task）
分析给定文本的情感倾向。

## 格式（Format）
{"sentiment": "positive|negative|neutral", "confidence": 0.0-1.0, "keywords": [...]}

## 约束（Constraints）
- 只返回 JSON，不要任何额外文字
- confidence 必须保留 2 位小数
- keywords 提取 1-3 个最能体现情感的词
```

### 对比效果

```
零样本输入: "这段话什么情感：太棒了"
零样本输出: "这段话表达的是积极正面的情感"

结构化输入: [加上面四要素]
结构化输出: {"sentiment":"positive","confidence":0.95,"keywords":["太棒了"]}
```

---

## 第三部分：L3 —— Few-shot Prompting

### 核心思想

给模型 2-5 个示例，让它"照着做"。

**Java 类比**：写单测——先给几个输入 → 预期输出的用例，测试框架就能理解你的意图。

### Few-shot 模板

```java
public class FewShotTemplate {

    // 推理规则 + 示例 + 待处理输入
    private static final String SQL_TRANSLATOR = """
        你是一个 SQL 专家。将自然语言翻译为 SQL。

        示例 1：
        输入："查询所有年龄大于18的用户"
        输出：SELECT * FROM users WHERE age > 18

        示例 2：
        输入："统计各部门的平均薪资"
        输出：SELECT dept, AVG(salary) FROM employees GROUP BY dept

        示例 3：
        输入："找出销售额最高的3个产品"
        输出：SELECT product_id, SUM(amount) AS total
             FROM orders GROUP BY product_id ORDER BY total DESC LIMIT 3

        现在请翻译：
        输入："%s"
        输出：""";

    public String translateToSQL(String naturalLanguage) {
        String prompt = SQL_TRANSLATOR.formatted(naturalLanguage);
        return llmClient.chat("openai", prompt);
    }
}
```

### Few-shot 示例设计原则

| 原则 | 说明 |
|------|------|
| **覆盖多样性** | 示例要覆盖正常情况 + 边界情况 |
| **由简到繁** | 前面的示例简单，后面的展示复杂能力 |
| **格式一致** | 所有示例的输入/输出格式完全相同 |
| **数量适中** | 2-5 个够用，太多浪费 token 还可能混淆 |

---

## 第四部分：动手实验

### 实验：对比 Zero-shot vs Few-shot

```python
from openai import OpenAI
client = OpenAI()

task = "将以下文本分类为：科技/体育/娱乐/财经\n文本：苹果公司发布了新一代iPhone，股价上涨3%"

# Zero-shot
resp_zero = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": task}]
)

# Few-shot
few_shot_prompt = """
将文本分类为：科技/体育/娱乐/财经

示例1：
文本：湖人队以102:99击败勇士队
分类：体育

示例2：
文本：央行宣布降息0.25个百分点
分类：财经

示例3：
文本：《阿凡达3》定档明年暑期
分类：娱乐

现在分类：
""" + task

resp_few = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": few_shot_prompt}]
)

print("Zero-shot:", resp_zero.choices[0].message.content)
print("Few-shot:", resp_few.choices[0].message.content)
```

---

## 今日检查清单

- [ ] 能画出 Prompt 工程 5 层金字塔
- [ ] 理解结构化指令的四要素（角色、任务、格式、约束）
- [ ] 能写出有效的 Few-shot Prompt
- [ ] 知道 Few-shot 示例设计的 4 个原则
- [ ] 跑通了 Zero-shot vs Few-shot 对比实验
- [ ] 了解什么时候不该用 Few-shot（简单任务，示例会浪费 token）

---

## 明天预告（Day 9）

**Chain of Thought + Self-Consistency**：让模型"一步步思考"，用投票提升推理准确率

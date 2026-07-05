# Day 13（7/17）：Few-shot 动态管理 + 自动评估

> 阶段：第2周 · Prompt Engineering 深入
> 主题：智能选择示例 + 用模型评估模型

---

## 今日目标

1. 实现动态 Few-shot 示例选择（根据输入找最相关的示例）
2. 用 LLM 自动评估输出质量
3. 建立 Prompt 迭代优化流程

---

## 第一部分：动态 Few-shot 选择

### 问题

固定示例不总是最优的——用户问 SQL 问题时，应该选 SQL 相关的示例，而不是固定展示翻译示例。

### 方案：用 Embedding 选最相关的示例

```java
@Component
public class DynamicFewShotManager {

    private final List<ExampleWithEmbedding> library = new ArrayList<>();

    /**
     * 注册示例
     */
    public void register(String input, String output) {
        float[] embedding = embeddingService.embed(input);
        library.add(new ExampleWithEmbedding(input, output, embedding));
    }

    /**
     * 根据用户输入，选 top-K 最相关的示例
     */
    public List<Example> select(String userInput, int k) {
        float[] queryEmbedding = embeddingService.embed(userInput);

        return library.stream()
            .sorted(Comparator.comparingDouble(
                e -> -cosineSim(queryEmbedding, e.embedding)))  // 相似度降序
            .limit(k)
            .map(e -> new Example(e.input, e.output))
            .toList();
    }

    record ExampleWithEmbedding(String input, String output, float[] embedding) {}
    record Example(String input, String output) {}
}

// 使用
String userInput = "查询销售额最高的产品";
List<Example> bestExamples = fewShotManager.select(userInput, 3);

String prompt = promptLoader.load("sql-translator")
    .addExamples(bestExamples)  // 动态选择的相关示例
    .set("input", userInput)
    .render();
```

### 效果

```
用户输入: "查询销售额最高的3个产品"

固定示例（静态）:
  示例1: 翻译"你好" → Hello  ← 不相关！
  示例2: 翻译"谢谢" → Thanks ← 不相关！

动态示例（Embedding匹配）:
  示例1: 统计各品类销量 → SELECT category, SUM(qty)...  ← 相关！
  示例2: 查询热门商品 → SELECT product, COUNT(*) ...     ← 相关！
```

---

## 第二部分：自动评估输出质量

### 用 LLM 评估 LLM

```java
@Service
public class OutputEvaluator {

    /**
     * 用一个"评委"模型评估"选手"模型
     */
    public EvaluationResult evaluate(String input, String output, String criteria) {
        String evalPrompt = """
            你是 Prompt 质量评估专家。

            评估以下输出是否满足要求：

            【输入】%s

            【输出】%s

            【评估标准】%s

            请评分并说明理由，JSON 格式：
            {
              "score": 1-10分,
              "pass": true/false,
              "issues": ["问题1", "问题2"],
              "suggestion": "改进建议"
            }
            """.formatted(input, output, criteria);

        return llmClient.chatForEntity("openai", evalPrompt,
                                        EvaluationResult.class);
    }

    record EvaluationResult(int score, boolean pass,
                            List<String> issues, String suggestion) {}
}
```

### 评估指标

| 指标 | 说明 | 评估方式 |
|------|------|---------|
| 格式正确性 | 输出是否符合指定格式 | 规则 + LLM |
| 事实准确性 | 有没有编造事实 | LLM 检测 |
| 完整性 | 有没有遗漏用户要求 | LLM 判断 |
| 简洁性 | 有没有冗余信息 | Token 计数 |
| 安全性 | 有没有不当内容 | Moderation API |

---

## 第三部分：Prompt 迭代优化流程

```
1. 写初版 Prompt
       ↓
2. 准备 10-20 个测试用例
       ↓
3. 批量运行 → 收集输出
       ↓
4. 自动评估（规则 + LLM 评分）
       ↓
5. 分析失败 case → 修改 Prompt
       ↓
6. 回到第 3 步，直到通过率 > 90%
```

### 批量评估工具

```java
@SpringBootTest
class PromptBatchEvaluator {

    @Autowired private OutputEvaluator evaluator;
    @Autowired private LlmClient llmClient;

    @Test
    void evaluateBatch() {
        List<TestCase> cases = loadTestCases();

        int passCount = 0;
        for (TestCase tc : cases) {
            String output = llmClient.chat("openai", tc.prompt());
            EvaluationResult result = evaluator.evaluate(
                tc.input(), output, tc.criteria());

            if (result.pass()) passCount++;
            System.out.printf("[%s] score=%d, issues=%s\n",
                result.pass() ? "PASS" : "FAIL",
                result.score(), result.issues());
        }

        System.out.printf("通过率: %d/%d (%.0f%%)\n",
            passCount, cases.size(), 100.0 * passCount / cases.size());
    }
}
```

---

## 动手任务

1. 实现动态 Few-shot 选择（用 Embedding 相似度）
2. 用 LLM 给 10 条问答打分，分析常见问题
3. 迭代优化一个 Prompt，将通过率从 60% 提到 90%

---

## 今日检查清单

- [ ] 实现了基于 Embedding 的动态 Few-shot 选择
- [ ] 用 LLM 自动评估输出质量
- [ ] 理解了 Prompt 迭代优化的完整流程
- [ ] 跑通了批量评估，计算了通过率

---

## 明天预告（Day 14 · 周总结）

**第2周总结 + Prompt 工具类完整实现**：回顾本周，完成一个完整的 Prompt 管理系统

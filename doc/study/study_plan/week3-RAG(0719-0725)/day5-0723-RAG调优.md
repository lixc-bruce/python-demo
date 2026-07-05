# Day 19（7/23）：RAG 效果调优

> 阶段：第3周 · RAG 检索增强生成
> 主题：高级检索优化技巧——让 RAG 从"能用"到"好用"

---

## 今日目标

1. 理解 RAG 常见失败模式及对应解决方案
2. 掌握混合检索（Dense + Sparse）
3. 了解 Re-rank、HyDE、Multi-Query

---

## 第一部分：RAG 失败模式诊断

| 症状 | 可能原因 | 解决方案 |
|------|---------|---------|
| 检索到的文档不相关 | 纯向量检索不够准 | 加 BM25 关键词匹配（混合检索） |
| 相关文档没被检索到 | 向量相似度有盲区 | Multi-Query 多路召回 |
| 检索到但不靠前 | 粗排不够准 | Re-rank 重排序 |
| 答案缺失关键信息 | chunk 太小，上下文不够 | 增大 chunk / 检索后扩展上下文 |
| 答案编造（幻觉） | LLM 忽略检索结果 | 加强 Prompt 约束 + 降低 temperature |
| 特定术语匹配差 | Embedding 不懂领域词汇 | 加关键词索引、Query 改写 |

---

## 第二部分：混合检索（Hybrid Search）

### Dense + Sparse 互补

```
Dense（稠密向量检索）:
  "年假" 和 "带薪休假" 能匹配（语义相近）
  但 "API" 和 "application programming interface" 可能匹配不准

Sparse（BM25 关键词检索）:
  "API" 能精确匹配 "API"
  但 "年假" 和 "带薪休假" 匹配不到（不同词）
```

### pgvector 混合检索实现

```sql
-- 混合检索函数
CREATE OR REPLACE FUNCTION hybrid_search(
    query_text TEXT,
    query_embedding VECTOR(1536),
    match_threshold FLOAT DEFAULT 0.7,
    match_count INT DEFAULT 10,
    keyword_weight FLOAT DEFAULT 0.3  -- BM25 权重
)
RETURNS TABLE(
    id BIGINT,
    content TEXT,
    doc_name VARCHAR,
    score FLOAT
) AS $$
BEGIN
    RETURN QUERY
    SELECT
        dc.id,
        dc.content,
        dc.doc_name,
        -- 加权融合分数
        (1 - keyword_weight) * (1 - (dc.embedding <=> query_embedding))
        + keyword_weight * ts_rank(
            to_tsvector('simple', dc.content),
            plainto_tsquery('simple', query_text)
        ) AS score
    FROM document_chunks dc
    WHERE dc.embedding <=> query_embedding < 1 - match_threshold  -- 向量筛选
    ORDER BY score DESC
    LIMIT match_count;
END;
$$ LANGUAGE plpgsql;
```

### Java 侧调用

```java
@Repository
public class HybridSearchRepository {

    @Autowired private JdbcTemplate jdbc;

    public List<Document> hybridSearch(String query, float[] embedding,
                                        int topK) {
        String sql = "SELECT * FROM hybrid_search(?, ?::vector, 0.7, ?, 0.3)";

        return jdbc.query(sql,
            (rs, rowNum) -> new Document(
                rs.getString("content"),
                Map.of("doc_name", rs.getString("doc_name"),
                       "score", rs.getDouble("score"))
            ),
            query, vectorToString(embedding), topK
        );
    }

    private String vectorToString(float[] vec) {
        return "[" + Arrays.stream(vec)
            .mapToObj(String::valueOf)
            .collect(Collectors.joining(",")) + "]";
    }
}
```

---

## 第三部分：Re-rank（重排序）

### 为什么需要？

粗排（向量检索）速度快但精度有限 → 召回 Top-20 → 精排 20 条 → 取 Top-4

```java
@Service
public class RerankService {

    // 用 Cross-Encoder 做精排
    // 也可用 LLM 做 pointwise 排序

    /**
     * LLM-based Re-rank
     */
    public List<Document> rerank(String question, List<Document> candidates, int topK) {
        StringBuilder prompt = new StringBuilder();
        prompt.append("对以下文档按照与问题的相关性排序，返回文档编号：\n\n");
        prompt.append("问题：").append(question).append("\n\n");

        for (int i = 0; i < candidates.size(); i++) {
            prompt.append(String.format("[%d] %s\n\n", i,
                candidates.get(i).getContent().substring(0,
                    Math.min(300, candidates.get(i).getContent().length()))));
        }
        prompt.append("按相关性从高到低返回文档编号，用逗号分隔：");

        String result = llmClient.chat("openai", prompt.toString());
        List<Integer> order = parseRanking(result);

        return order.stream()
            .filter(i -> i < candidates.size())
            .limit(topK)
            .map(candidates::get)
            .toList();
    }
}
```

---

## 第四部分：HyDE（假设文档嵌入）

### 核心思路

```
传统：用户问题 → Embedding → 检索
      问题：用户问题和文档用的措辞不同，语义 gap 大

HyDE：用户问题 → LLM生成"假设答案" → Embedding（假设答案） → 检索
      优势：假设答案的措辞风格更接近知识库文档
```

### 实现

```java
public List<Document> hydeSearch(String question, int topK) {
    // 1. 让 LLM 生成一个假设答案
    String hypotheticalAnswer = llmClient.chat("openai",
        "请用一段话回答以下问题（即使不知道确切答案，也请基于常识给出假设性回答）：\n"
        + question);

    // 2. 用假设答案（而不是原问题）的 Embedding 去检索
    List<Document> docs = vectorStore.similaritySearch(
        SearchRequest.defaults()
            .withQuery(hypotheticalAnswer)  // ← 关键区别
            .withTopK(topK)
    );

    return docs;
}
```

---

## 第五部分：效果对比矩阵

| 方案 | 检索精度 | 延迟 | 成本 | 实现复杂度 |
|------|---------|------|------|-----------|
| 纯向量检索 | ★★★ | 快 | 低 | 简单 |
| 混合检索 | ★★★★ | 中 | 低 | 中等 |
| + Re-rank | ★★★★★ | 慢 | 中 | 中等 |
| + HyDE | ★★★★ | 慢 | 中（多1次LLM调用） | 简单 |
| + Multi-Query | ★★★★ | 慢 | 中 | 简单 |

**推荐组合**：混合检索 + Re-rank，性价比最高。

---

## 今日检查清单

- [ ] 能诊断 RAG 的 5 种常见失败模式
- [ ] 理解 Dense 和 Sparse 检索的互补关系
- [ ] 知道 Re-rank 的作用和实现方式
- [ ] 了解 HyDE 的核心思路

---

## 明天预告（Day 20）

**动手实战**：完整的文档问答系统 + JMeter 压测

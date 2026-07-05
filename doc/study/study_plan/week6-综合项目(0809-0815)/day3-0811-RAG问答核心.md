# Day 38（8/11）：RAG 问答核心 + 流式输出

> 阶段：第6周 · 综合实战项目
> 主题：实现问答接口、来源引用、流式输出

---

## 今日目标

1. 实现完整的 RAG 问答接口
2. 答案带来源引用
3. 支持流式输出

---

## 第一部分：RAG 问答 Service

```java
@Service
public class RagService {

    @Autowired private VectorStore vectorStore;
    @Autowired private ChatClient.Builder builder;

    /**
     * 普通问答
     */
    public AnswerWithSources ask(String question, String department) {
        // 1. 检索
        List<Document> docs = vectorStore.similaritySearch(
            SearchRequest.defaults()
                .withQuery(question)
                .withTopK(4)
                .withFilterExpression("department == '" + department + "'")
        );

        if (docs.isEmpty()) {
            return new AnswerWithSources("未找到相关文档", List.of(), 0);
        }

        // 2. 构建带编号的上下文
        StringBuilder context = new StringBuilder();
        for (int i = 0; i < docs.size(); i++) {
            Document doc = docs.get(i);
            context.append(String.format("[%d] (来源: %s)\n%s\n\n",
                i + 1,
                doc.getMetadata().get("filename"),
                doc.getContent()));
        }

        // 3. 生成答案
        String answer = builder.build().prompt()
            .system("""
                你是企业知识库助手。基于资料回答问题。

                规则：
                - 用 [1] [2] 标注每条信息的来源编号
                - 资料不足时明确说明
                - 不要编造信息
                - 回答末尾列出"参考文档"
                """)
            .user("资料：\n{context}\n\n问题：{question}")
            .build(context.toString(), question)
            .call()
            .content();

        // 4. 提取来源
        List<Source> sources = docs.stream()
            .map(d -> new Source(
                d.getMetadata().get("filename").toString(),
                d.getContent().substring(0,
                    Math.min(150, d.getContent().length())) + "..."
            ))
            .distinct()
            .toList();

        return new AnswerWithSources(answer, sources,
            sources.stream().mapToInt(Source::hashCode).sum());
    }

    /**
     * 流式问答
     */
    public Flux<String> askStream(String question, String department) {
        List<Document> docs = vectorStore.similaritySearch(
            SearchRequest.defaults()
                .withQuery(question)
                .withTopK(4)
                .withFilterExpression("department == '" + department + "'")
        );

        String context = docs.stream()
            .map(Document::getContent)
            .collect(Collectors.joining("\n\n---\n\n"));

        return builder.build().prompt()
            .system("基于资料回答，资料中没有就说不知道。")
            .user("资料：{context}\n\n问题：{question}")
            .build(context, question)
            .stream()
            .content();
    }

    record Source(String filename, String snippet) {}
    record AnswerWithSources(String answer, List<Source> sources, int totalSources) {}
}
```

---

## 第二部分：问答 API

```java
@RestController
@RequestMapping("/api/qa")
public class QaController {

    @Autowired private RagService ragService;
    @Autowired private JdbcTemplate jdbc;

    @PostMapping("/ask")
    public RagService.AnswerWithSources ask(@RequestBody AskRequest req) {
        // 记录对话
        RagService.AnswerWithSources result =
            ragService.ask(req.question(), req.department());

        jdbc.update(
            """INSERT INTO conversations (user_id, question, answer, sources)
               VALUES (?, ?, ?, ?::jsonb)""",
            req.userId(), req.question(),
            result.answer(), toJson(result.sources())
        );

        return result;
    }

    @PostMapping(value = "/ask/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<String> askStream(@RequestBody AskRequest req) {
        return ragService.askStream(req.question(), req.department());
    }

    /** 反馈 */
    @PostMapping("/feedback")
    public Map<String, Object> feedback(@RequestBody FeedbackRequest req) {
        jdbc.update(
            "UPDATE conversations SET feedback = ? WHERE id = ?",
            req.feedback(), req.conversationId()
        );
        return Map.of("success", true);
    }

    record AskRequest(String question, String department,
                      String userId) {}
    record FeedbackRequest(Long conversationId, String feedback) {}
}
```

---

## 第三部分：权限控制

### 部门隔离

```java
@Component
public class AuthorizationFilter {

    /**
     * 根据用户部门限制检索范围
     */
    public String getFilterExpression(String userId) {
        // 从用户系统获取部门
        String userDept = userService.getDepartment(userId);

        // 公开文档 + 用户部门的文档
        return "department in ('public', '" + userDept + "')";
    }
}
```

### 集成到问答

```java
@PostMapping("/ask")
public AnswerWithSources ask(@RequestBody AskRequest req,
                               @RequestHeader("X-User-Id") String userId) {
    String filter = authorizationFilter.getFilterExpression(userId);

    List<Document> docs = vectorStore.similaritySearch(
        SearchRequest.defaults()
            .withQuery(req.question())
            .withTopK(4)
            .withFilterExpression(filter)  // ← 部门隔离
    );
    // ... 后续逻辑
}
```

---

## 第四部分：对话历史

```java
@Service
public class ConversationService {

    @Autowired private JdbcTemplate jdbc;

    public List<Map<String, Object>> getHistory(String userId, int limit) {
        return jdbc.queryForList(
            """SELECT id, question, answer, feedback, created_at
               FROM conversations
               WHERE user_id = ?
               ORDER BY created_at DESC
               LIMIT ?""",
            userId, limit
        );
    }

    public Map<String, Object> getStats() {
        return jdbc.queryForMap(
            """SELECT
                 COUNT(*) as total_questions,
                 COUNT(CASE WHEN feedback = 'like' THEN 1 END) as likes,
                 COUNT(CASE WHEN feedback = 'dislike' THEN 1 END) as dislikes
               FROM conversations"""
        );
    }
}
```

---

## 今日检查清单

- [ ] /api/qa/ask 问答接口可用
- [ ] 答案带来源引用 [1] [2]
- [ ] 流式输出正常
- [ ] 部门权限隔离生效
- [ ] 对话历史可查询
- [ ] 反馈接口可用

---

## 明天预告（Day 39）

**高级功能**：前端界面 + 管理后台

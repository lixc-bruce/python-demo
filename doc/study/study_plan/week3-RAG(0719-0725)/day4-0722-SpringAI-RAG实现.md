# Day 18（7/22）：Spring AI RAG 完整实现

> 阶段：第3周 · RAG 检索增强生成
> 主题：端到端的文档问答系统

---

## 今日目标

1. 实现完整的 RAG 问答 Controller
2. 支持流式输出
3. 显示答案引用来源
4. 支持多轮对话（带历史记录）

---

## 第一部分：RAG 问答核心 Service

```java
@Service
public class RagService {

    @Autowired private VectorStore vectorStore;
    @Autowired private ChatClient.Builder chatClientBuilder;

    /**
     * 基础 RAG 问答
     */
    public AnswerWithSources ask(String question) {
        // 1. 检索相关文档
        List<Document> docs = vectorStore.similaritySearch(
            SearchRequest.defaults()
                .withQuery(question)
                .withTopK(4)
        );

        if (docs.isEmpty()) {
            return new AnswerWithSources("未找到相关文档", List.of());
        }

        // 2. 组装上下文
        String context = docs.stream()
            .map(d -> String.format("[来源: %s]\n%s",
                d.getMetadata().get("doc_name"), d.getContent()))
            .collect(Collectors.joining("\n\n---\n\n"));

        // 3. 生成答案
        String systemPrompt = """
            你是企业知识库助手。基于提供的资料回答问题。

            规则：
            - 如果资料中有答案，准确回答并标注来源
            - 如果资料中没有答案，明确说"根据现有资料无法回答"
            - 不要编造资料中没有的信息
            - 回答要简洁、结构化
            """;

        String answer = chatClientBuilder.build().prompt()
            .system(systemPrompt)
            .user("资料：\n{context}\n\n问题：{question}")
            .build(context, question)
            .call()
            .content();

        // 4. 提取来源
        List<String> sources = docs.stream()
            .map(d -> d.getMetadata().get("doc_name").toString())
            .distinct()
            .toList();

        return new AnswerWithSources(answer, sources);
    }

    /**
     * 流式 RAG 问答
     */
    public Flux<String> askStream(String question) {
        List<Document> docs = vectorStore.similaritySearch(
            SearchRequest.defaults().withQuery(question).withTopK(4)
        );

        String context = docs.stream()
            .map(Document::getContent)
            .collect(Collectors.joining("\n\n---\n\n"));

        return chatClientBuilder.build().prompt()
            .system("基于资料回答，资料中没有就说不知道。")
            .user("资料：{context}\n\n问题：{question}")
            .build(context, question)
            .stream()
            .content();
    }

    record AnswerWithSources(String answer, List<String> sources) {}
}
```

---

## 第二部分：RAG Controller

```java
@RestController
@RequestMapping("/api/rag")
public class RagController {

    @Autowired private RagService ragService;

    /** 普通问答 */
    @PostMapping("/ask")
    public RagService.AnswerWithSources ask(@RequestBody AskRequest req) {
        return ragService.ask(req.question());
    }

    /** 流式问答 */
    @PostMapping(value = "/ask/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<String> askStream(@RequestBody AskRequest req) {
        return ragService.askStream(req.question());
    }

    record AskRequest(String question) {}
}
```

---

## 第三部分：多轮对话 RAG

### 问题

单轮 RAG 每次独立提问，没有上下文记忆。用户追问时需要知道上一轮问的是什么。

### 实现：压缩对话历史

```java
@Service
public class ConversationalRagService {

    @Autowired private VectorStore vectorStore;
    @Autowired private ChatClient.Builder builder;

    // 对话历史（实际应用用 Redis）
    private final Map<String, List<Message>> sessions = new ConcurrentHashMap<>();

    public String chat(String sessionId, String question) {
        List<Message> history = sessions.getOrDefault(sessionId, new ArrayList<>());

        // 1. 用最近的对话上下文改写查询
        String rewrittenQuery = question;
        if (!history.isEmpty()) {
            String lastAnswer = history.get(history.size() - 1).content();
            rewrittenQuery = builder.build().prompt()
                .user("结合上文改写用户问题，使其独立完整：\n上文回答：{last}\n用户追问：{q}")
                .build(lastAnswer, question)
                .call().content();
        }

        // 2. 用改写后的查询去检索（比原始问题更准）
        List<Document> docs = vectorStore.similaritySearch(
            SearchRequest.defaults().withQuery(rewrittenQuery).withTopK(4)
        );

        String context = docs.stream()
            .map(Document::getContent)
            .collect(Collectors.joining("\n\n"));

        // 3. 带历史生成
        String answer = builder.build().prompt()
            .messages(history)  // 传入历史
            .system("基于资料回答。如果资料不足，明确说明。")
            .user("资料：{context}\n\n问题：{question}")
            .build(context, question)
            .call().content();

        // 4. 更新历史
        history.add(new UserMessage(question));
        history.add(new AssistantMessage(answer));

        // 保持历史窗口（只保留最近 10 轮）
        if (history.size() > 20) {
            history = history.subList(history.size() - 20, history.size());
        }
        sessions.put(sessionId, history);

        return answer;
    }
}
```

---

## 第四部分：引用来源显示

```java
public AnswerWithCitations askWithCitations(String question) {
    List<Document> docs = vectorStore.similaritySearch(
        SearchRequest.defaults().withQuery(question).withTopK(4)
    );

    // 给每个文档块编号
    StringBuilder contextBuilder = new StringBuilder();
    for (int i = 0; i < docs.size(); i++) {
        Document doc = docs.get(i);
        contextBuilder.append(String.format("[%d] (%s) %s\n\n",
            i + 1,
            doc.getMetadata().get("doc_name"),
            doc.getContent()));
    }
    String context = contextBuilder.toString();

    String prompt = """
        基于以下资料回答。在回答中用 [1] [2] 等标注信息来源。

        资料：
        {context}

        问题：{question}

        回答时格式：
        - 正文用 [1] [2] 标注每条信息的来源
        - 答案末尾列出参考文献
        """;

    String answer = chatClientBuilder.build().prompt()
        .user(prompt)
        .build(context, question)
        .call().content();

    // 解析来源信息
    List<Citation> citations = docs.stream()
        .map(d -> new Citation(
            d.getMetadata().get("doc_name").toString(),
            d.getContent().substring(0, Math.min(100, d.getContent().length())) + "..."
        ))
        .toList();

    return new AnswerWithCitations(answer, citations);
}

record Citation(String docName, String snippet) {}
record AnswerWithCitations(String answer, List<Citation> citations) {}
```

---

## 今日检查清单

- [ ] RAG 问答接口可用（/api/rag/ask）
- [ ] 流式输出正常工作
- [ ] 多轮对话能记住上下文
- [ ] 答案能标注引用来源
- [ ] 检索不到相关内容时能正确说"不知道"

---

## 明天预告（Day 19）

**RAG 效果调优**：混合检索、Re-rank、HyDE、Multi-Query 等高级优化技巧

# Day 25（7/29）：Agent 循环深入

> 阶段：第4周 · Agent + Function Calling
> 主题：错误恢复、上下文压缩、生产级 Agent 设计

---

## 今日目标

1. 实现 Agent 的错误恢复和重试机制
2. 解决 Context Window 膨胀问题（上下文压缩）
3. 设计生产级 Agent 的架构

---

## 第一部分：错误恢复机制

### Agent 的常见失败模式

| 失败 | 症状 | 处理 |
|------|------|------|
| 工具调用参数错误 | 传了错误类型的参数 | 捕获异常，将错误信息返回给模型 |
| 工具执行超时 | 外部 API 响应慢 | 设置超时 + 降级返回值 |
| 模型陷入循环 | 反复调用同一工具 | 检测重复调用 + 强制终止 |
| 工具不存在 | 模型编造了不存在的工具 | 返回明确错误，引导模型重试 |

### 实现

```java
@Service
public class RobustAgentService {

    private static final int MAX_STEPS = 10;
    private static final int MAX_RETRIES = 3;
    private static final Duration TOOL_TIMEOUT = Duration.ofSeconds(10);

    public AgentResult execute(String task) {
        List<Message> messages = new ArrayList<>();
        messages.add(new SystemMessage("你是智能助手。如果工具调用失败，请尝试其他方式或告知用户。"));
        messages.add(new UserMessage(task));

        Set<String> recentToolCalls = new LinkedHashSet<>() {
            @Override
            protected boolean removeEldestEntry(Map.Entry eldest) {
                return size() > 5;  // 只保留最近5次调用
            }
        };

        for (int step = 0; step < MAX_STEPS; step++) {
            var response = callModel(messages);
            Message msg = response.getResult().getOutput();

            if (!hasToolCalls(msg)) {
                return AgentResult.success(msg.getContent(), step + 1);
            }

            // 检测循环调用
            String callSignature = extractCallSignature(msg);
            if (!recentToolCalls.add(callSignature)) {
                log.warn("检测到重复调用: {}", callSignature);
                messages.add(new UserMessage("你刚才已经调用过这个工具了，请尝试其他方法或给出当前已有信息。"));
                continue;
            }

            // 执行工具（带错误恢复）
            List<Message> toolResults = executeWithRetry(msg);
            messages.add(msg);
            messages.addAll(toolResults);

            // 上下文压缩检测
            messages = compressIfNeeded(messages);
        }

        return AgentResult.failure("超过最大步数限制");
    }

    private List<Message> executeWithRetry(Message msg) {
        AssistantMessage am = (AssistantMessage) msg;
        List<Message> results = new ArrayList<>();

        for (ToolCall tc : am.getToolCalls()) {
            for (int retry = 0; retry < MAX_RETRIES; retry++) {
                try {
                    String result = executeWithTimeout(tc);
                    results.add(new ToolResponseMessage(tc.getId(), result));
                    break;
                } catch (TimeoutException e) {
                    if (retry == MAX_RETRIES - 1) {
                        results.add(new ToolResponseMessage(tc.getId(),
                            "工具执行超时，请告知用户稍后重试"));
                    }
                } catch (Exception e) {
                    results.add(new ToolResponseMessage(tc.getId(),
                        "工具调用失败: " + e.getMessage() + "。请尝试其他参数或方法。"));
                    break;
                }
            }
        }
        return results;
    }
}
```

---

## 第二部分：上下文压缩

### 问题

Agent 每次调用工具都会往 messages 里追加工具调用记录和结果 → Context Window 快速膨胀 → 超过限制时模型"失忆"

### 解决方案一：滑动窗口

```java
private List<Message> slidingWindow(List<Message> messages, int maxMessages) {
    // 保留 system message + 最近 N 条消息
    if (messages.size() <= maxMessages) return messages;

    Message system = messages.get(0);  // 保留 system prompt
    List<Message> recent = messages.subList(
        messages.size() - maxMessages, messages.size());

    List<Message> result = new ArrayList<>();
    result.add(system);
    result.addAll(recent);
    return result;
}
```

### 解决方案二：摘要压缩

```java
private List<Message> compressWithSummary(List<Message> messages) {
    if (messages.size() < 20) return messages;  // 不需要压缩

    Message system = messages.get(0);

    // 取中间的"旧"消息
    List<Message> oldMessages = messages.subList(1, messages.size() - 10);
    List<Message> recentMessages = messages.subList(
        messages.size() - 10, messages.size());

    // 用 LLM 将旧消息压缩为摘要
    String oldText = oldMessages.stream()
        .map(m -> m.getContent() != null ? m.getContent()
                 : "[Tool Call: " + m.toString() + "]")
        .collect(Collectors.joining("\n"));

    String summary = chatClient.prompt()
        .user("将以下对话历史压缩为简短摘要（保留关键信息）：\n{history}")
        .build(oldText)
        .call().content();

    List<Message> result = new ArrayList<>();
    result.add(system);
    result.add(new UserMessage("【对话历史摘要】" + summary));
    result.addAll(recentMessages);

    return result;
}
```

---

## 第三部分：生产级 Agent 架构

```
┌──────────────────────────────────────────┐
│              AgentOrchestrator            │
│  ┌────────┐  ┌────────┐  ┌────────────┐  │
│  │Planner │  │Executor│  │MemoryMgr   │  │
│  │ 任务分解│  │ 工具调用│  │ 记忆/压缩  │  │
│  └────────┘  └────────┘  └────────────┘  │
│  ┌────────┐  ┌────────┐  ┌────────────┐  │
│  │Monitor │  │Fallback│  │AuditLog    │  │
│  │ 监控告警│  │ 降级策略│  │ 审计日志    │  │
│  └────────┘  └────────┘  └────────────┘  │
└──────────────────────────────────────────┘
```

### 关键设计原则

1. **设置步数上限**：防止无限循环
2. **工具调用超时**：每个工具调用设 timeout
3. **Context 预算管理**：给 system/工具结果/历史分配 token 预算
4. **审计日志**：记录每一步的输入输出，方便排查
5. **降级策略**：工具不可用时返回降级信息而非崩溃

---

## 今日检查清单

- [ ] 实现了工具调用的错误恢复（异常 → 告知模型重试）
- [ ] 实现了循环检测（重复调用同一工具时强制终止）
- [ ] 实现了上下文压缩（摘要或滑动窗口）
- [ ] 理解了生产级 Agent 的架构设计

---

## 明天预告（Day 26）

**动手：数据库问答 Agent**——用户说人话，模型生成 SQL → 执行 → 解读结果

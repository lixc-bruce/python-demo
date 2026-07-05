# Day 5（7/9）：Java 调用多模型 API

> 阶段：第1周 · LLM 基础认知 + API 编程
> 主题：Spring AI 调用 OpenAI / DeepSeek / Ollama + 流式输出

---

## 今日目标

1. 用 Spring AI 接入 OpenAI（GPT-4o）
2. 用 Spring AI 接入 DeepSeek（国产性价比之选）
3. 用 Ollama 本地跑模型，Java 侧调用
4. 实现流式输出（Streaming）

---

## 第一部分：多模型接入

### 架构设计

```
                    ┌─────────────────┐
                    │  ChatController │
                    └───────┬─────────┘
                            │
                    ┌───────▼─────────┐
                    │  ChatService    │  ← 统一接口
                    │  (Interface)    │
                    └───────┬─────────┘
                            │
            ┌───────────────┼───────────────┐
            ▼               ▼               ▼
    ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
    │ OpenAIService│ │DeepSeekService│ │ OllamaService│
    └──────────────┘ └──────────────┘ └──────────────┘
```

### 配置多模型 application.yml

```yaml
spring:
  ai:
    openai:
      api-key: ${OPENAI_API_KEY}
      base-url: https://api.openai.com
      chat:
        options:
          model: gpt-4o
          temperature: 0.7

    # Spring AI 1.0+ 支持多模型配置
    deepseek:
      api-key: ${DEEPSEEK_API_KEY}
      base-url: https://api.deepseek.com
      chat:
        options:
          model: deepseek-chat
          temperature: 0.7

    ollama:
      base-url: http://localhost:11434
      chat:
        options:
          model: qwen2.5:7b
```

### Java 代码：统一调用接口

```java
@Service
public class MultiModelService {

    // OpenAI
    private final OpenAiChatModel openAiChatModel;
    // DeepSeek（通过 OpenAI 兼容接口）
    private final OpenAiChatModel deepSeekChatModel;
    // Ollama
    private final OllamaChatModel ollamaChatModel;

    public MultiModelService(
            OpenAiChatModel openAiChatModel,
            @Qualifier("deepSeekChatModel") OpenAiChatModel deepSeekChatModel,
            OllamaChatModel ollamaChatModel) {
        this.openAiChatModel = openAiChatModel;
        this.deepSeekChatModel = deepSeekChatModel;
        this.ollamaChatModel = ollamaChatModel;
    }

    public String chat(String model, String message) {
        ChatModel chatModel = switch (model.toLowerCase()) {
            case "openai"   -> openAiChatModel;
            case "deepseek" -> deepSeekChatModel;
            case "ollama"   -> ollamaChatModel;
            default -> throw new IllegalArgumentException("Unknown model: " + model);
        };

        return chatModel.call(new Prompt(message)).getResult()
                .getOutput().getContent();
    }
}
```

---

## 第二部分：流式输出（Streaming）

### 为什么需要流式？

普通调用：等模型生成完整回复 → 一次性返回（可能等 10 秒）
流式调用：模型生成一个 token 就返回一个 token（像 ChatGPT 逐字输出）

### Java 实现流式输出

```java
@RestController
public class StreamController {

    private final ChatClient chatClient;

    public StreamController(ChatClient.Builder builder) {
        this.chatClient = builder.build();
    }

    // SSE（Server-Sent Events）流式输出
    @PostMapping(value = "/chat/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<String> chatStream(@RequestBody String message) {
        return chatClient.prompt()
            .user(message)
            .stream()
            .content();
    }
}
```

### 前端接收流式（HTML + JS）

```html
<script>
async function sendMessage() {
    const response = await fetch('/chat/stream', {
        method: 'POST',
        body: JSON.stringify(message),
        headers: {'Content-Type': 'application/json'}
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        // 逐 token 追加到页面
        document.getElementById('output').innerHTML += decoder.decode(value);
    }
}
</script>
```

---

## 第三部分：Ollama 本地模型

### 安装与启动

```bash
# 安装 Ollama（https://ollama.com 下载）
# 拉取模型
ollama pull qwen2.5:7b
ollama pull llama3.1:8b

# 运行
ollama serve  # 默认 http://localhost:11434
```

### Java 调用 Ollama

```java
// Spring AI 集成了 Ollama，配置即可用
// application.yml:
// spring.ai.ollama.base-url=http://localhost:11434
// spring.ai.ollama.chat.options.model=qwen2.5:7b

@RestController
public class OllamaController {

    private final OllamaChatModel ollamaChatModel;

    public OllamaController(OllamaChatModel ollamaChatModel) {
        this.ollamaChatModel = ollamaChatModel;
    }

    @PostMapping("/chat/local")
    public String localChat(@RequestBody String message) {
        return ollamaChatModel.call(new Prompt(message))
                .getResult().getOutput().getContent();
    }
}
```

---

## 动手任务

1. 分别用 OpenAI、DeepSeek、Ollama 调用同一个问题，对比回答质量、速度、成本
2. 实现流式输出接口，用 curl 测试 SSE 效果
3. 配置 Ollama，在本地无网环境下跑通问答

---

## 今日检查清单

- [ ] 用 Spring AI 调通了 OpenAI API
- [ ] 用 Spring AI 调通了 DeepSeek API
- [ ] 用 Ollama 在本地跑起了开源模型
- [ ] Java 成功调用了本地 Ollama 模型
- [ ] 实现了流式输出接口
- [ ] 对比了三个模型的回答质量差异

---

## 明天预告（Day 6）

**多模型对比深入**：封装工具类、JSON 模式输出、不同模型选型决策

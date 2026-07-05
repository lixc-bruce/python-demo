# 第四阶段详细规划：生成式AI & 大模型

> 面向Java程序员，充分利用已有工程素养，高效切入LLM生态

---

## Java程序员的定位

你的优势：工程能力强、懂系统设计、Java生态熟
你的策略：**以Java为主战场做LLM应用层，用Python补模型层**（只在必要时用）

```
Java（应用层）: Spring AI / LangChain4j → 业务系统、Agent、RAG
Python（模型层）: HuggingFace / PyTorch → 微调、推理、数据处理
```

---

## 总览（5周 + 2个进阶项目）

| 周次 | 主题 | 核心产出 |
|------|------|---------|
| 第1周 | LLM核心概念 + API编程 | 调用API完成对话、分类、摘要 |
| 第2周 | Prompt Engineering深入 | 掌握Few-shot、CoT、结构化输出 |
| 第3周 | RAG（检索增强生成）| 基于Spring AI做一个文档问答系统 |
| 第4周 | Agent + Function Calling | 让模型调数据库、调接口、多步推理 |
| 第5周 | 微调 + 部署 | 用Python微调小模型，Java侧部署调用 |
| 进阶 | 综合项目 | 选做一个有深度的项目 |

---

## 第1周：LLM核心概念 + API编程

### 本周目标
搞清楚LLM的运作原理，能用Java调用主流模型API。

### Day 1-2：核心概念

必须理解这几个概念（用Java类比帮助记忆）：

| AI概念 | Java类比 | 说明 |
|--------|---------|------|
| Token | 字符/字节 | 模型计费的基本单位，1个中文字约2个token |
| Context Window | JVM堆内存 | 模型一次能"看见"的最大文本量 |
| Temperature | 随机种子 | 控制输出随机性，0=确定性，1=发散 |
| Top-P | 截断阈值 | 核采样，和temperature配合控制输出多样性 |
| System Prompt | 接口契约 | 定义模型的角色、边界、输出格式 |
| Embedding | hashCode() | 把文本映射到高维向量，语义相近的文本向量也相近 |
| Attention | HashMap查找 | 输入中每个词对其他词的重要程度 |

**关键理解——GPT架构（decoder-only）做的是"下一个token预测"：**

```
输入: "中国的首都是"
模型计算每个token的概率 → "北"(0.3) "南"(0.01) "上"(0.02) ...
输出: "北" → 拼回输入 → "中国的首都是北" → 继续预测 → "京"
这就是"自回归生成"
```

### Day 3-4：Java调用API

```java
// Spring AI 示例（主流推荐）
// 依赖：spring-ai-openai-spring-boot-starter

@RestController
public class ChatController {

    private final ChatClient chatClient;

    public ChatController(ChatClient.Builder builder) {
        this.chatClient = builder.build();
    }

    @PostMapping("/chat")
    public String chat(@RequestBody String message) {
        return chatClient.prompt()
            .user(message)
            .call()
            .content();
    }
}
```

配置文件 `application.yml`：
```yaml
spring:
  ai:
    openai:
      api-key: ${OPENAI_API_KEY}
      chat:
        options:
          model: gpt-4o
          temperature: 0.7
```

### Day 5-6：对比调用不同模型

| 接入方式 | 适用场景 |
|----------|---------|
| OpenAI SDK / API | GPT-4o, GPT-4o-mini |
| Claude API | Opus 4 / Sonnet 4.6（复杂推理） |
| 国产模型 API | DeepSeek(便宜)、通义千问、文心一言 |
| Ollama（本地）| Llama 3, Qwen 等开源模型本地跑 |

### Day 7：动手任务
写一个工具类，支持切换不同模型提供商，实现对话、流式输出、JSON模式输出。

---

## 第2周：Prompt Engineering 深入

### 本周目标
学会"编程"模型，不写代码就让模型按你的意图输出。

### 核心技巧

**1. Few-shot Prompting（类比：写单测用例）**
```
你是个SQL专家。输入自然语言，输出SQL。

示例：
输入："查询所有年龄大于18的用户"  → SELECT * FROM users WHERE age > 18
输入："统计各部门的平均薪资"      → SELECT dept, AVG(salary) FROM employees GROUP BY dept
输入："找出销售额最高的3个产品"   → SELECT product_id, SUM(amount) ... (你来完成)
```

**2. Chain of Thought（类比：一步步debug）**
```
不加CoT："这个数学题答案是42"
加CoT："让我们一步步分析：首先...然后...因此答案是42"
```

**3. 结构化输出（类比：DTO）**
让模型返回固定JSON格式，直接反序列化到Java对象：
```java
// Spring AI 的 BeanOutputConverter
record SentimentResult(String sentiment, double score, String reason) {}

SentimentResult result = chatClient.prompt()
    .user("分析这段文字的情感: {text}")
    .call()
    .entity(SentimentResult.class);  // 自动映射到record
```

**4. 模型选型决策树**
```
任务简单、成本敏感 → GPT-4o-mini / DeepSeek
任务复杂、需要推理 → Claude Opus 4 / GPT-4o
需要工具调用/结构化 → GPT-4o / Claude Sonnet 4.6
代码生成/补全 → Claude Sonnet 4.6 / DeepSeek Coder
本地部署/数据不出域 → Qwen / Llama + Ollama
```

### Day 7：动手任务
封装一个 PromptTemplate 工具类，支持变量注入、Few-shot 模板管理、输出格式校验。

---

## 第3周：RAG（检索增强生成） ★核心技能

### 本周目标
用 Spring AI 搭建一个完整的 RAG 系统，这是企业级LLM应用的最常见形态。

### RAG的本质
```
用户提问 → 向量检索相关文档 → 把文档当上下文塞进prompt → LLM生成答案
```

就像给模型配了一个"搜索引擎"——不需要重新训练模型，就能让它回答私有知识。

### 架构

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  文档上传     │ → │  文档解析     │ → │  文本切块     │
│  (PDF/DOCX)  │    │  (Tika)      │    │  (Splitter)  │
└──────────────┘    └──────────────┘    └──────┬───────┘
                                               │
                                               ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  LLM生成     │ ← │  上下文组装   │ ← │  向量检索     │
│  (GPT/Claude)│    │  (Prompt拼装) │    │  (相似度搜索) │
└──────────────┘    └──────────────┘    └──────┬───────┘
                                               │
                                               ▼
                                        ┌──────────────┐
                                        │  向量数据库    │
                                        │  (Milvus/PG)  │
                                        └──────────────┘
```

### 技术选型（Java生态）

| 组件 | 推荐方案 | 备选 |
|------|---------|------|
| 框架 | Spring AI | LangChain4j |
| 文档解析 | Apache Tika (Java原生) | - |
| Embedding模型 | text-embedding-3-small | bge-large-zh（中文） |
| 向量数据库 | PostgreSQL + pgvector | Milvus / Chroma |
| 对话模型 | 按场景选型（见第2周） | - |

### 关键实现

```java
// 1. 文档读取与切分
@Configuration
public class RagConfig {

    @Bean
    public VectorStore vectorStore(JdbcTemplate jdbcTemplate,
                                    EmbeddingModel embeddingModel) {
        return new PgVectorStore(jdbcTemplate, embeddingModel);
    }

    @Bean
    public CommandLineRunner ingest(VectorStore vectorStore) {
        return args -> {
            // 加载PDF文档，按语义切块
            List<Document> docs = new TikaDocumentReader("classpath:/knowledge/")
                .read()
                .stream()
                .flatMap(doc -> new TokenTextSplitter(800, 100)
                    .split(doc).stream())
                .toList();
            // 向量化后存入PG
            vectorStore.accept(docs);
        };
    }
}

// 2. 检索增强问答
@RestController
public class RagController {

    @Autowired private VectorStore vectorStore;
    @Autowired private ChatClient.Builder builder;

    @PostMapping("/ask")
    public String ask(@RequestBody String question) {
        // 检索Top3相关文档
        List<Document> context = vectorStore.similaritySearch(
            SearchRequest.defaults().withQuery(question).withTopK(3)
        );

        // 把检索到的文档塞到prompt里
        String contextText = context.stream()
            .map(Document::getContent)
            .collect(Collectors.joining("\n\n"));

        return builder.build().prompt()
            .system("基于以下资料回答问题。如果资料中没有答案，请明确说不知道。")
            .user("参考资料:\n{context}\n\n问题: {question}")
            .build(question, contextText)
            .call()
            .content();
    }
}
```

### 进阶：RAG效果调优（实战核心）

| 问题 | 解决方案 |
|------|---------|
| 检索不准 | 调chunk_size，用更好的embedding模型，加query重写 |
| 检索漏掉 | 混合检索（向量 + BM25关键词），多路召回 |
| 答案幻觉 | 要求引用原文，降低temperature |
| 回答太慢 | 缓存常见问题的答案，改用更快的模型 |
| 跨文档推理 | 用GraphRAG建立知识图谱关系 |

### Day 5-7：动手任务
1. 把自己的技术文档/博客作为知识库
2. 对比不同chunk_size的检索效果
3. 加一个"显示引用来源"功能
4. 用 JMeter 压测一下QPS

---

## 第4周：Agent + Function Calling

### 本周目标
让模型"能动起来"——自主调用工具、执行任务。

### Function Calling 是什么

```
用户: "查一下北京的天气，如果下雨就提醒我带伞"

模型决定调用:
  → get_weather(city="北京")
  → 收到: {"weather": "雨", "temp": 15}
  → 模型生成: "北京今天有雨，温度15°C，建议带伞"
```

在Java里，这就是模型自动决定调哪个Service方法、传什么参数。

### Spring AI 实现

```java
// 1. 定义工具（就是普通的Spring Bean方法）
@Component
public class WeatherTools {

    @Tool(name = "get_weather", description = "查询指定城市的天气")
    public String getWeather(@ToolParam(description = "城市名称") String city) {
        // 调用实际天气API
        return weatherApi.query(city);
    }

    @Tool(name = "send_email", description = "发送邮件")
    public String sendEmail(
            @ToolParam(description = "收件人") String to,
            @ToolParam(description = "邮件主题") String subject,
            @ToolParam(description = "邮件内容") String body) {
        emailService.send(to, subject, body);
        return "邮件已发送";
    }
}

// 2. 调用时自动绑上工具
@RestController
public class AgentController {

    @Autowired private WeatherTools weatherTools;
    @Autowired private ChatClient.Builder builder;

    @PostMapping("/agent")
    public String agent(@RequestBody String task) {
        return builder.build().prompt()
            .user(task)
            .tools(weatherTools)  // 把工具列表告诉模型
            .call()
            .content();
    }
}
```

### Agent 的层级

| 层级 | 能力 | 例子 |
|------|------|------|
| L1: 单步调用 | 一次调用一个工具 | 查天气 |
| L2: 多步调用 | 多次调用工具组合 | 查订单→查物流→发邮件 |
| L3: 条件判断 | 根据结果决定下一步 | 查询库存→如果没了→推荐替代品 |
| L4: 自主规划 | 分解任务+执行+验证 | "帮我做个PPT" → 搜索资料→生成大纲→填充内容→排版 |

### Day 5-7：动手任务
1. 做一个"数据库问答"Agent：用户说人话，模型生成SQL → 执行 → 解读结果
2. 做一个"会议安排"Agent：查日历 → 找人空闲时间 → 预订会议室 → 发邮件
3. 加日志，观察模型每一步的推理过程（tool_calls是什么、参数是什么）

---

## 第5周：模型微调 + 本地部署

### 本周目标
了解模型训练侧，不要求精通，但要知道什么场景需要微调、怎么做。

### 什么时候需要微调？

| 场景 | 推荐方案 | 不用微调 |
|------|---------|---------|
| 私有知识问答 | RAG（第3周） | ✅ |
| 让模型遵循特定格式 | Prompt / Few-shot（第2周） | ✅ |
| 让模型学会"新知识" | RAG优先，定期更新知识库 | ✅ |
| 改变模型语气/风格 | 微调！ | ❌ |
| 让模型学会"新能力"（如分类任务）| 微调！ | ❌ |
| 极大降低成本（用小模型替代大模型）| 微调！ | ❌ |

### 微调实操（Python侧，1天就够）

```python
# 用 LoRA 微调 Qwen2.5（在Colab上免费GPU就能跑）
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from datasets import Dataset

# 1. 准备数据（JSONL格式，你写Java工具生成）
# {"instruction": "判分类别", "input": "商品坏了怎么退", "output": "售后"}
# {"instruction": "判分类别", "input": "这个多少钱", "output": "咨询"}

# 2. 加载模型 + LoRA配置
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B")
lora_config = LoraConfig(r=8, lora_alpha=32, target_modules=["q_proj","v_proj"])
model = get_peft_model(model, lora_config)  # 只训练0.1%参数

# 3. 训练
trainer = SFTTrainer(model=model, train_dataset=dataset, ...)
trainer.train()

# 4. 导出合并
model.merge_and_unload().save_pretrained("./my-model")
```

### Java侧：部署调用微调后的模型

```java
// 方案1: Ollama 本地部署
// 导出为GGUF格式 → Ollama加载 → Java通过HTTP调用
// http://localhost:11434/api/generate

// 方案2: vLLM 高性能推理
// Python侧启动vLLM服务 → Java直接调OpenAI兼容API
// curl http://localhost:8000/v1/chat/completions
```

### Ollama 常用操作（Java程序员快速上手）

```bash
# 拉模型
ollama pull qwen2.5:7b
ollama pull llama3.1:8b

# 导入微调后的模型
# 1. 创建Modelfile
# FROM ./my-model.gguf

# 2. 创建模型
ollama create my-custom-model -f Modelfile

# 3. Java调用（HTTP API，和调OpenAI一样的接口）
# POST http://localhost:11434/api/chat
```

### Day 5-7：动手任务
1. 准备100条自己的训练数据（写个Java程序生成JSONL）
2. 在Colab上微调小模型（Qwen2.5-1.5B或0.5B，免费GPU够用）
3. 用Ollama在本地部署，Java侧对接调用
4. 对比微调前后的输出效果

---

## 综合进阶项目（完成后写在简历上）

### 项目一：企业内部知识库助手（1-2周）

```
技术栈：Spring Boot + Spring AI + PostgreSQL/pgvector + Vue3

功能：
├── 文档管理：上传PDF/Word/Markdown，自动解析入库
├── 智能问答：RAG检索 + LLM生成 + 来源引用
├── 多轮对话：带历史记录的上下文连续问答
├── 权限控制：按部门/角色限制可检索的文档范围
└── 反馈闭环：用户对答案点赞/踩，自动优化检索策略
```

### 项目二：智能客服Agent（2-3周）

```
技术栈：Spring Boot + LangChain4j + Redis + MongoDB

功能：
├── 意图识别：自动判断售后/咨询/投诉/转人工
├── 多步查询：查订单→查物流→查退换货政策→给出完整答复
├── 工单系统：需要人工处理时自动创建工单、分配坐席
├── 知识库联动：客服无法回答时反馈到知识库，触发补录流程
└── 数据看板：解决率、满意度、热门问题Top10
```

---

## Java AI 生态速查表

| 框架/工具 | 用途 | 推荐度 |
|-----------|------|-------|
| **Spring AI** | 一站式LLM应用开发，Spring全家桶集成 | ★★★★★ |
| **LangChain4j** | Java版LangChain，API丰富 | ★★★★☆ |
| **Apache Tika** | 文档解析（PDF/Word/HTML...） | ★★★★★ |
| **pgvector** | PostgreSQL向量扩展，DBA友好 | ★★★★★ |
| **Ollama** | 本地模型运行，一键启动 | ★★★★★ |
| **DefaultRedisVectorStore** | 基于Redis的向量存储 | ★★★☆☆ |
| **Chroma + HTTP** | 轻量向量库，Java通过HTTP调 | ★★★★☆ |
| **PostgreSQL** | 关系库 + 向量检索二合一 | ★★★★★ |

---

## 额外资源（Java程序员向）

- **Spring AI 官方文档**：https://docs.spring.io/spring-ai/reference/
- **LangChain4j 教程**：https://docs.langchain4j.dev/
- **DeepSeek API**（便宜好用，测试阶段首选）：https://platform.deepseek.com/api-docs
- **Ollama 官网**：https://ollama.com/

---

## 检查清单（第4阶段完成标准）

- [ ] 能用Java调用至少3个不同厂商的模型API
- [ ] 掌握Few-shot、CoT、结构化输出等Prompt技巧
- [ ] 独立搭建过一个RAG系统（文档→检索→生成→引用）
- [ ] 实现过至少一个Function Calling Agent
- [ ] 在本地用Ollama跑过开源模型并用Java调用
- [ ] 了解什么时候用微调、什么时候用RAG、什么时候用Prompt
- [ ] 完成至少一个可以写进简历的综合项目

# 第四阶段：生成式 AI & 大模型 —— 详细学习规划

> 原始路线图第四章节的深度展开版本，预计 **4-6 周**（业余时间），适合有深度学习基础的工程实践者。

---

## 学习目标

完成本阶段后，你将能够：

1. 理解 GPT 类模型的完整技术链路（Tokenizer → Embedding → Decoder → 推理）
2. 独立搭建 RAG 问答系统
3. 使用 HuggingFace 微调开源模型
4. 基于 API（OpenAI / Claude）实现 Agent demo
5. 了解扩散模型（Stable Diffusion）的基本原理与管线

---

## 第一部分：LLM 基础认知（第1周）

### 1.1 语言模型发展简史（1天）

理解技术演进，建立知识坐标系：

| 阶段 | 代表 | 关键突破 |
|------|------|---------|
| 统计语言模型 | n-gram | 用概率建模文本 |
| 神经语言模型 | Word2Vec, GloVe | 词向量、分布式表示 |
| 预训练时代 | ELMo, GPT-1, BERT | 大规模无监督预训练 |
| Scaling Law | GPT-2, GPT-3 | 参数越大能力越强 |
| 对齐时代 | InstructGPT, ChatGPT | RLHF 让模型听人话 |
| 开源生态 | LLaMA, Mistral, DeepSeek | 开源追赶闭源 |

### 1.2 Tokenization（1天）

**核心概念**：将自然语言文本转换为模型可处理的离散 token ID。

**必须掌握**：

- BPE（Byte Pair Encoding）的原理 —— GPT 系列使用的分词算法
- 常用 tokenizer：tiktoken（OpenAI）、sentencepiece、HuggingFace tokenizers
- 关键概念：vocab_size、special tokens、padding/truncation、context window

**动手**：

```python
# 用 tiktoken 观察不同模型的分词差异
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4")
tokens = enc.encode("人工智能正在改变世界")
print(tokens, [enc.decode([t]) for t in tokens])

# 对比：同一个中文句子，不同 tokenizer 的 token 数差异
# gpt-4 (cl100k_base) vs gpt-3.5 (p50k_base)
```

**思考题**：

1. 为什么中文的 token 效率通常低于英文？（一个汉字可能被拆分成多个 token）
2. tokenizer 的 vocab_size 大小有什么 trade-off？

### 1.3 Embedding（1天）

**核心概念**：将离散 token ID 映射为稠密连续向量，语义相近的词向量也相近。

**必须掌握**：

- Token Embedding + Positional Encoding 的组合
- 上下文相关 vs 上下文无关的 Embedding
- Embedding 的几何意义：余弦相似度衡量语义距离
- 常用 Embedding 模型：text-embedding-3、bge、m3e、Jina

**动手**：

```python
from openai import OpenAI
client = OpenAI()

# 生成两个句子的 embedding
resp1 = client.embeddings.create(input="我喜欢编程", model="text-embedding-3-small")
resp2 = client.embeddings.create(input="写代码是我的爱好", model="text-embedding-3-small")

# 计算余弦相似度
import numpy as np
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print(cosine_sim(resp1.data[0].embedding, resp2.data[0].embedding))
# 预期：高相似度（> 0.85）
```

### 1.4 Decoder-only 架构（2天）

**核心概念**：GPT 系列使用的自回归生成架构。

**必须搞懂的技术细节**：

1. **自回归生成**：逐 token 预测下一个 token —— P(token_t | token_1, ..., token_{t-1})
2. **Causal Attention Mask**：下三角掩码，确保当前 token 只能看到之前的 token
3. **生成策略**：
   - Greedy decoding（贪心解码）
   - Temperature sampling（温度采样）
   - Top-k / Top-p sampling（核采样）
   - Beam search（束搜索）
4. **KV Cache**：推理加速的核心技术 —— 缓存已计算的 Key 和 Value，避免重复计算

**动手**：

```python
# 手写 causal self-attention 的前向传播（numpy 实现）
import numpy as np

def causal_self_attention(X, W_Q, W_K, W_V, W_O, d_k, mask_value=-1e9):
    """
    X: (seq_len, d_model)
    返回: (seq_len, d_model) 因果自注意力的输出
    """
    seq_len = X.shape[0]

    Q = X @ W_Q  # (seq_len, d_k)
    K = X @ W_K
    V = X @ W_V

    scores = Q @ K.T / np.sqrt(d_k)  # (seq_len, seq_len)

    # 构造下三角 causal mask
    mask = np.triu(np.ones((seq_len, seq_len)), k=1) * mask_value
    scores = scores + mask

    attn_weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    output = attn_weights @ V @ W_O

    return output

# 测试
seq_len, d_model, d_k = 4, 8, 4
X = np.random.randn(seq_len, d_model)
W_Q = np.random.randn(d_model, d_k)
W_K = np.random.randn(d_model, d_k)
W_V = np.random.randn(d_model, d_k)
W_O = np.random.randn(d_k, d_model)

out = causal_self_attention(X, W_Q, W_K, W_V, W_O, d_k)
print("输出 shape:", out.shape)  # (4, 8)

# 验证 causal：第 i 个位置的 attention 只分布在 0..i 上
```

**推荐资源**：

- Andrej Karpathy "[Let's build GPT from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)"—— 必看
- Jay Alammar "[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)" —— 可视化理解架构

---

## 第二部分：生成式 AI 关键技术（第2-3周）

### 2.1 Prompt Engineering（2天）

**核心理念**：不修改模型参数，通过设计输入文本引导模型行为。

**实用技巧体系**：

```
Prompt 工程金字塔（由简到繁）：

L5: 自动化提示优化（DSPy / 自动 prompt 搜索）
L4: Chain / Graph / Tree of Thought（多步推理结构的编排）
L3: Few-shot + 角色设定 + 格式约束
L2: 结构化指令（明确角色、任务、格式、约束）
L1: 零样本直接提问（基础但不可靠）
```

**必须掌握的具体技术**：

| 技术 | 原理 | 适用场景 |
|------|------|---------|
| Few-shot | 给2-5个示例 | 特定格式输出、分类任务 |
| Chain-of-Thought | 加 "Let's think step by step" | 数学推理、逻辑分析 |
| 角色设定 | System prompt 定人设 | Chatbot、客服 |
| 结构化输出 | 指定 JSON/Markdown 格式 | 可编程消费输出的场景 |
| Self-Consistency | 多次采样投票 | 提高推理准确率 |

**动手**：

```python
# 对比：有无 CoT 对推理任务的影响
import openai

question = "小明有5个苹果，给了小红2个，又买了3个，现在有几个？"

# 无 CoT
resp1 = openai.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": f"回答问题：{question}"}]
)

# 有 CoT
resp2 = openai.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": f"请分步骤推理回答：{question}"}]
)

print("普通回答:", resp1.choices[0].message.content)
print("---")
print("CoT回答:", resp2.choices[0].message.content)
```

### 2.2 RAG（检索增强生成）（3天）★ 重点

**核心理念**：给 LLM 外挂一个可检索的知识库，解决幻觉和知识时效性问题。

**RAG 完整技术链路**：

```
┌─────────────────────────────────────────────────────┐
│                     离线索引阶段                       │
│  文档 → 分块(Chunking) → Embedding → 向量数据库存储     │
└─────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────┐
│                     在线查询阶段                       │
│  用户提问 → Embedding → 向量检索 Top-K →               │
│  拼接 Prompt（问题+检索上下文） → LLM 生成答案           │
└─────────────────────────────────────────────────────┘
```

**每个环节的深入点**：

1. **文档分块（Chunking）**
   - 固定大小分块（如 512 tokens，重叠 128 tokens）
   - 语义分块（按段落、按标题层级）
   - 递归分块（LangChain RecursiveCharacterTextSplitter）
   - Chunk size 的 trade-off：太小丢失上下文，太大数据噪声多

2. **向量数据库选型**

   | 数据库 | 特点 | 适用场景 |
   |--------|------|---------|
   | Chroma | 轻量、本地、开发友好 | 原型验证、小规模 |
   | Milvus | 分布式、高性能、GPU索引 | 生产、大规模 |
   | Pinecone | 全托管、零运维 | 不想管基础设施 |
   | Qdrant | Rust实现、过滤强 | 性能敏感 + 复杂过滤 |
   | FAISS | Meta开源库 | 嵌入已有系统 |

3. **检索优化**

   - **混合检索**：稠密向量检索 + BM25 稀疏检索（关键词匹配）
   - **Re-ranking**：用 Cross-Encoder 对召回结果重排序，提升精度
   - **HyDE**：先让 LLM 生成假设答案，用假设答案做检索（减少 query-doc 语义 gap）
   - **Multi-Query**：同一问题生成多个变体，分别检索取并集

4. **生成优化**

   - 引用标注：要求 LLM 在回答中注明信息来源
   - 上下文窗口管理：Token 预算分配（多少给检索结果、多少给对话历史、多少给 prompt）
   - Lost in the Middle 问题：LLM 对长上下文的中间位置信息不敏感

**动手项目：本地文档问答系统**

```python
# Step 1: 准备文档并分块
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# 加载文档
loader = TextLoader("./my_notes.txt")  # 替换为自己的文档
documents = loader.load()

# 分块
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", "。", ".", " "]
)
chunks = text_splitter.split_documents(documents)
print(f"共 {len(chunks)} 个 chunk")

# Step 2: 向量化并存入 Chroma
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# Step 3: 检索 + 问答
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOpenAI

qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4o", temperature=0),
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 4})
)

response = qa_chain.invoke({"query": "你的问题"})
print(response["result"])
```

**挑战进阶**：

- 实现混合检索（dense + sparse）
- 加入 Re-ranking 模块
- 处理表格、图片等多模态文档

### 2.3 模型微调 Fine-tuning（3天）

**核心理念**：在预训练模型基础上，用特定任务数据继续训练，让模型适配特定场景。

**微调方法全景**：

```
全量微调 (Full Fine-tuning)
  ├── 更新所有参数，需要大量显存
  └── 效果最好，但成本最高

参数高效微调 (PEFT)
  ├── LoRA / QLoRA ★ 目前最主流
  ├── Adapter
  ├── Prefix Tuning
  └── Prompt Tuning

指令微调 (Instruction Tuning)
  └── 用 (指令, 回答) 对训练，让模型学会遵循指令

RLHF / DPO
  └── 基于人类偏好数据对齐模型行为
```

**LoRA 深入理解**：

- 核心思想：冻结原始权重 W，训练低秩分解矩阵 A×B 作为增量
- h = Wx + BAx（其中 B∈R^{d×r}, A∈R^{r×k}, r << min(d,k)）
- r（rank）典型值：8-64，r 越小可训参数越少
- QLoRA = LoRA + 4-bit 量化，单张 3090 就能微调 7B 模型

**动手：HuggingFace LoRA 微调**

```python
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

# 1. 准备数据（示例：自定义指令数据）
data = Dataset.from_list([
    {"instruction": "将以下句子翻译成英文：今天天气真好", "output": "The weather is really nice today."},
    {"instruction": "将以下句子翻译成英文：我喜欢学习AI", "output": "I enjoy learning AI."},
    # ... 更多数据（建议至少 100-500 条高质量数据）
])

def format_example(example):
    return {
        "text": f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"
    }

# 2. 加载模型
model_name = "Qwen/Qwen2.5-1.5B-Instruct"  # 小模型，适合练习
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 3. LoRA 配置
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                    # rank
    lora_alpha=32,           # scaling factor
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # 目标模块
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # 查看可训练参数占比（通常 < 1%）

# 4. 训练
training_args = TrainingArguments(
    output_dir="./lora_output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,
)

# ... trainer.train()
```

**微调实践经验**：

- 数据质量 > 数据数量，100条精心筛选的数据可能优于1000条噪声数据
- 学习率通常设 1e-4 ~ 5e-4（比全量微调高）
- 过拟合检测：训练 loss 持续下降但验证 loss 上升
- 微调后必须做评估（自动指标 + 人工抽检）

### 2.4 RLHF 与对齐（1天）

**核心理念**：让模型的输出符合人类偏好（有用性、诚实性、无害性）。

**技术路径对比**：

| 方法 | 原理 | 优缺点 |
|------|------|--------|
| RLHF | 训练 reward model → PPO 优化策略 | 效果稳定但训练复杂 |
| DPO | 直接从偏好对学习，不需要 reward model | 更简单、更稳定，逐渐成为主流 |
| KTO | 不需要成对偏好数据，只需单条反馈 | 数据获取更灵活 |

**关键论文**（按阅读优先级）：

1. *Training language models to follow instructions with human feedback* (InstructGPT) —— RLHF 经典
2. *Direct Preference Optimization* (DPO) —— 简化版 RLHF
3. *Constitutional AI* —— 用 AI 监督 AI 的思路

---

## 第三阶段：扩散模型基础（第3周，2天）

### 3.1 扩散模型核心思想

**一句话**：先对图像逐步加噪变成纯噪声（前向过程），再学习从噪声逐步去噪还原图像（反向过程），生成时从随机噪声出发去噪即可得到新图像。

**学习路径**：

1. DDPM（Denoising Diffusion Probabilistic Models）—— 奠基论文
2. DDIM —— 加速采样
3. Stable Diffusion —— 在 latent space 做扩散（大幅降低计算量）

### 3.2 Stable Diffusion 管线组件

```
┌──────────────────────────────────────────────┐
│                   文本 Prompt                  │
└──────────────────┬───────────────────────────┘
                   ↓
┌──────────────────────────────────────────────┐
│  CLIP Text Encoder：把 prompt 变成条件向量      │
└──────────────────┬───────────────────────────┘
                   ↓
┌──────────────────────────────────────────────┐
│  VAE Encoder：把图像压缩到 latent space         │
│  ← →                                         │
│  VAE Decoder：把 latent 还原为像素图像           │
└──────────────────┬───────────────────────────┘
                   ↓
┌──────────────────────────────────────────────┐
│  UNet + Cross-Attention：在 latent space 中     │
│  根据文本条件逐步去噪（实际的"扩散"发生在这里）     │
└──────────────────────────────────────────────┘
```

**理解要点**：

- **为什么用 Latent Space？** 512×512 图像在像素空间直接扩散计算量巨大，VAE 压缩 8× 后在更小的空间操作
- **CLIP 的角色**：文本条件注入 UNet 的 cross-attention 层，让去噪过程"知道"要生成什么
- **Classifier-Free Guidance**：同时做有条件和无条件的去噪，通过 scale 参数控制文本遵循程度（CFG scale, 通常 7-9）

### 3.3 动手

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

prompt = "A cat wearing a scientist lab coat, digital art, detailed"
image = pipe(prompt, num_inference_steps=30, guidance_scale=7.5).images[0]
image.save("cat_scientist.png")
print("图片已保存")
```

**探索题**：

1. 对比不同 CFG scale（1, 3, 7, 15, 20）的图像差异
2. 尝试 img2img：给一张草图 + prompt，让 SD 生成成品
3. 尝试 ControlNet：用边缘图/姿态图精准控制生成

---

## 第四阶段：Agent 智能体（第4-5周）

### 4.1 Agent 核心范式（2天）

**核心理念**：让 LLM 不仅能回答，还能**使用工具、制定计划、自主行动**。

**Agent = LLM + 工具 + 记忆 + 规划**

```
┌─────────────────────────────────────────────┐
│                  Agent 循环                   │
│                                              │
│   用户输入 → 思考(Think) → 行动(Act)          │
│                  ↑              ↓            │
│                  └── 观察(Observe) ←────────  │
│                                              │
│   循环直到任务完成或达到最大步数                │
└─────────────────────────────────────────────┘
```

**主流 Agent 范式**：

| 范式 | 核心思想 | 代表框架 |
|------|---------|---------|
| ReAct | 交替进行 Reasoning 和 Action | LangChain Agent |
| Plan-and-Execute | 先制定完整计划，再逐步执行 | BabyAGI, TaskWeaver |
| Multi-Agent | 多个 Agent 分工协作（角色扮演） | AutoGen, CrewAI |
| Code-as-Action | 用代码生成作为动作 | Open Interpreter, CodeAct |

### 4.2 工具调用 Tool Use（1天）

**核心**：通过 function calling 让模型调用外部函数。

```python
# 定义工具
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的实时天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名, e.g. Beijing"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "搜索互联网获取最新信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"}
                },
                "required": ["query"]
            }
        }
    }
]

# Agent 循环伪代码
def agent_loop(user_query, max_steps=10):
    messages = [{"role": "user", "content": user_query}]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
        )

        msg = response.choices[0].message

        if msg.tool_calls:
            # LLM 要调用工具
            for tool_call in msg.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)

                # 执行工具
                result = execute_tool(func_name, func_args)

                # 将工具结果加入历史
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                })
        else:
            # LLM 给出了最终回答
            return msg.content

    return "达到最大步数限制"
```

### 4.3 记忆系统（1天）

Agent 的记忆分为三个层次：

| 层次 | 存储内容 | 技术实现 | 生存周期 |
|------|---------|---------|---------|
| 工作记忆 | 当前对话上下文 | Messages 数组 | 单次会话 |
| 短期记忆 | 近几轮对话摘要 | 滑动窗口 + 摘要压缩 | 几次会话 |
| 长期记忆 | 用户偏好、事实知识 | 向量数据库 + RAG | 跨会话持久化 |

### 4.4 动手项目（3天）

**项目一：个人 AI 助手 Agent**

```python
# 目标：一个能查天气、搜索网页、设置提醒的 Agent

# 工具实现
def get_weather(city: str) -> str:
    """调用天气 API"""
    # 使用免费 API，如 wttr.in
    import requests
    resp = requests.get(f"https://wttr.in/{city}?format=3")
    return resp.text

import datetime
reminders = []

def set_reminder(task: str, time_str: str) -> str:
    reminders.append({"task": task, "time": time_str})
    return f"已设置提醒：{task}，时间：{time_str}"

def get_current_time() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# OpenAI function calling 集成
# ... 完整 Agent 循环
```

**项目二：Multi-Agent 协作（进阶）**

用 CrewAI 或 AutoGen 搭建两个 Agent 协作完成任务：

- **研究员 Agent**：负责搜索和收集信息
- **写手 Agent**：根据研究员收集的信息撰写报告

```python
# CrewAI 示例（概念代码）
from crewai import Agent, Task, Crew

researcher = Agent(
    role="研究员",
    goal="深入调研指定主题，收集关键信息",
    backstory="你是一名经验丰富的研究分析师",
    tools=[web_search_tool],
)

writer = Agent(
    role="写手",
    goal="根据调研材料撰写清晰、结构化的报告",
    backstory="你是一名专业的技术写作者",
)

research_task = Task(description="调研 Transformer 架构的最新进展", agent=researcher)
writing_task = Task(description="撰写一份 3 页的研究报告", agent=writer)

crew = Crew(agents=[researcher, writer], tasks=[research_task, writing_task])
result = crew.kickoff()
```

---

## 第五阶段：综合实战项目（第5-6周）

选择一个以下项目作为本阶段的"毕业设计"，建议投入 **1 周**。

### 项目选项

| 项目 | 技术栈 | 难度 | 成果 |
|------|--------|------|------|
| 私人知识库问答 | RAG + Chroma + FastAPI + Streamlit | ★★★ | 可部署的 Web 应用 |
| 智能客服 Bot | Agent + Function Calling + 知识库 | ★★★☆ | 多轮对话、能查订单/退款的 Bot |
| 论文阅读助手 | RAG + PDF解析 + 摘要生成 + 翻译 | ★★★ | 上传论文自动生成笔记 |
| 代码审查 Agent | Agent + Git API + Code Review Prompt | ★★★★ | 自动化 PR Review |
| 数据标注助手 | Agent + Few-shot + 结构化输出 | ★★★ | 自动标注文本分类/NER 数据 |

### 以"私人知识库问答"为例的详细拆解

```
第1天：环境搭建（FastAPI + Streamlit + Chroma）
第2天：文档解析模块（支持 PDF/Word/Markdown/TXT）
第3天：向量数据库模块（Embedding + 存储 + 检索 + Re-rank）
第4天：问答逻辑（Prompt 模板 + 引用标注 + 流式输出）
第5天：前端界面（Streamlit 或 Gradio） + 联调
第6天：优化边界情况 + 写 README
第7天：部署上线（Docker + HuggingFace Spaces / Railway）
```

---

## 每周时间分配建议（4-6周版）

| 周次 | 理论学习（40%） | 动手实践（60%） | 产出 |
|------|---------------|----------------|------|
| 第1周 | Tokenization + Embedding + Decoder 架构 | 手写 causal attention + tokenizer 实验 | 笔记 + 代码 |
| 第2周 | Prompt Engineering + RAG 原理 | 搭建 RAG 问答系统 | 可运行 RAG demo |
| 第3周 | Fine-tuning 方法 + 扩散模型基础 | LoRA 微调 + SD 生成 | 微调模型 + 生成图片 |
| 第4周 | Agent 范式 + Tool Use + 记忆系统 | Agent demo（单 Agent） | 可交互 Agent |
| 第5周 | Multi-Agent + 高级 RAG 技巧 | Multi-Agent 协作 demo | 完整项目 |
| 第6周 | 复习 + 补充薄弱环节 + 毕业项目 | 综合项目开发 | 可展示的毕业项目 |

---

## 必读论文清单（按阶段）

### 入门必读（3篇）

1. **Attention Is All You Need** (2017) —— Transformer 起源，读完才算入门
2. **Language Models are Few-Shot Learners** (GPT-3, 2020) —— 理解 Scaling 和 In-Context Learning
3. **Training language models to follow instructions** (InstructGPT, 2022) —— 理解 RLHF

### 按方向选读

| 方向 | 论文 |
|------|------|
| RAG | *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020) |
| LoRA | *LoRA: Low-Rank Adaptation of Large Language Models* (2021) |
| Agent | *ReAct: Synergizing Reasoning and Acting in Language Models* (2022) |
| 推理 | *Chain-of-Thought Prompting Elicits Reasoning* (2022) |
| 扩散 | *Denoising Diffusion Probabilistic Models* (DDPM, 2020) |
| DPO | *Direct Preference Optimization* (2023) |

---

## 推荐资源（第四阶段特供）

### 视频课程

- **Andrej Karpathy "Neural Networks: Zero to Hero"** —— 尤其第7讲 "Let's build GPT from scratch"
- **李沐《动手学深度学习》第7-8章** —— 中文讲解现代 RNN/Transformer
- **吴恩达 "ChatGPT Prompt Engineering for Developers"** (DeepLearning.AI 短课) —— 2小时快速上手
- **吴恩达 "LangChain for LLM Application Development"** —— RAG 入门
- **吴恩达 "Building Systems with the ChatGPT API"** —— Agent 入门

### 博客/教程

- **Jay Alammar 的博客** —— 最优秀的 AI 可视化讲解
- **Lilian Weng 的博客** (lilianweng.github.io) —— OpenAI 研究员的深度技术博客
- **HuggingFace NLP Course** (huggingface.co/learn) —— 动手学 transformers 生态

### 模型体验

- **ChatGPT / Claude** —— 理解最强闭源模型的能力边界
- **HuggingFace Chat** —— 免费体验各种开源模型
- **Groq / Together AI** —— 体验极速推理

---

## 检查清单

完成本阶段后，逐一确认：

### 能讲清楚的概念

- [ ] Tokenization 为什么重要，BPE 怎么工作的
- [ ] Embedding 的几何意义和用途
- [ ] Decoder-only 和 Encoder-Decoder 的区别和各自适用场景
- [ ] Self-Attention 的计算步骤和计算复杂度
- [ ] RAG 的完整链路和每个环节的优化方向
- [ ] LoRA 的原理和为什么能省显存
- [ ] Agent 循环（Think-Act-Observe）的运作机制
- [ ] 扩散模型"加噪-去噪"的直觉理解

### 能跑通的代码

- [ ] 从零手写 causal self-attention（numpy）
- [ ] 基于 LangChain/LlamaIndex 的 RAG 问答系统
- [ ] 使用 HuggingFace PEFT 微调一个开源模型
- [ ] 调用 API 实现带 tool use 的 Agent
- [ ] 使用 diffusers 库生成图像

### 能展示的项目

- [ ] GitHub 上有至少 1 个完整的毕业项目（含 README + 部署链接）

---

## 常见问题与陷阱

1. **RAG 检索质量差？** → 检查 chunk size、尝试混合检索、加 Re-ranking
2. **微调后模型变笨了？** → 灾难性遗忘，考虑混合通用数据 + 任务数据一起训练
3. **Agent 陷入循环？** → 设置 max_steps 上限、优化 prompt 引导收敛
4. **显存不够微调？** → QLoRA（4-bit）+ 梯度检查点 + 小 batch
5. **开源模型中文不好？** → 选国内模型：Qwen / DeepSeek / ChatGLM 系列
6. **生成内容不安全？** → 输入过滤 + 输出审核 + OpenAI Moderation API

---

> **下一步**：完成本阶段后，进入路线图第五阶段（MLOps & 工程化），学习将模型部署上生产。

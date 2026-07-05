# Day 15（7/19）：RAG 概念与完整链路

> 阶段：第3周 · RAG 检索增强生成
> 主题：理解 RAG 为什么是 LLM 应用的核心模式

---

## 今日目标

1. 理解 RAG 的核心动机（解决什么问题）
2. 掌握 RAG 的完整技术链路
3. 能画出 RAG 架构图

---

## 第一部分：为什么需要 RAG？

### LLM 的三大先天缺陷

| 问题 | 说明 | 例子 |
|------|------|------|
| **知识截止** | 训练数据有截止日期 | "昨天发生了什么？" → 不知道 |
| **幻觉** | 编造不存在的事实 | "某某论文说了X" → 实际上没说过 |
| **私有知识** | 不知道企业内部信息 | "公司请假流程是什么？" → 不知道 |

### RAG 的解决思路

**不给模型装新知识，而是给模型配一个"搜索引擎"。**

```
传统方式: 重训模型（成本高、周期长）
RAG方式:  用户提问 → 从知识库搜相关文档 → 把文档给模型参考 → 回答
```

**Java 类比**：
- 传统方式 = 让程序员背下所有 API 文档（不可能）
- RAG 方式 = 程序员遇到问题时 Google 一下（实际工作方式）

---

## 第二部分：RAG 完整链路

```
┌─────────────────────────────────────────────┐
│               离线索引阶段                     │
│                                              │
│  PDF/Word/MD → 文本解析 → 分块(Chunking)      │
│       → Embedding向量化 → 存入向量数据库       │
└─────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────┐
│               在线查询阶段                     │
│                                              │
│  用户提问 → Embedding向量化 → 向量检索Top-K    │
│    → 拼接Prompt(问题+检索到的文档) → LLM生成   │
│    → 返回答案（+ 引用来源）                    │
└─────────────────────────────────────────────┘
```

### 每个环节的作用

| 环节 | 做什么 | 影响什么 |
|------|--------|---------|
| 文档解析 | PDF/Word → 纯文本 | 输入质量 |
| 文本分块 | 长文档切小段 | 检索精度 |
| Embedding | 文本 → 向量 | 语义匹配质量 |
| 向量存储 | 存向量+建索引 | 检索速度 |
| 检索 | 找到最相关的 Top-K | 答案相关性 |
| Prompt 拼接 | 组装上下文 | 答案完整性 |
| LLM 生成 | 基于上下文回答 | 答案质量 |

---

## 第三部分：RAG vs 微调 vs Prompt

```
什么时候用 RAG？
  ✅ 需要模型知道"最新"信息（新闻、文档）
  ✅ 需要模型访问"私有"知识（企业知识库）
  ✅ 需要模型"引用来源"（合规要求）
  ✅ 知识频繁更新（不想每次重训模型）

什么时候用微调？
  ✅ 改变模型的"行为风格"（语气、格式）
  ✅ 教会模型特定"能力"（如分类任务）
  ✅ 让小模型替代大模型（蒸馏）

什么时候用 Prompt？
  ✅ 临时性的任务指令
  ✅ 需要 Few-shot 引导
```

---

## 第四部分：动手 —— 最简单的 RAG Demo

先用 Python 快速体验 RAG 的核心流程（不超过 50 行）：

```python
from openai import OpenAI
import numpy as np

client = OpenAI()

# ===== 离线索引阶段 =====

# 模拟知识库（实际应该从文档加载）
documents = [
    "公司的年假政策：入职满1年享5天年假，满3年享10天，满5年享15天。",
    "请假流程：在OA系统提交申请 → 直属领导审批 → HR备案。紧急情况可先电话请假后补流程。",
    "加班政策：工作日加班1.5倍工资，周末2倍，法定节假日3倍。加班需提前申请。",
    "公司地址：北京市海淀区中关村大街1号，地铁4号线中关村站A口出。",
]

# 向量化
doc_embeddings = []
for doc in documents:
    resp = client.embeddings.create(input=doc, model="text-embedding-3-small")
    doc_embeddings.append(resp.data[0].embedding)

# ===== 在线查询阶段 =====

def ask(question, top_k=2):
    # 1. 问题向量化
    q_resp = client.embeddings.create(input=question, model="text-embedding-3-small")
    q_emb = q_resp.data[0].embedding

    # 2. 检索最相关的文档
    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    scores = [(cosine_sim(q_emb, doc_emb), doc)
              for doc_emb, doc in zip(doc_embeddings, documents)]
    scores.sort(reverse=True)
    top_docs = [doc for _, doc in scores[:top_k]]

    # 3. 拼接 Prompt
    context = "\n\n".join(top_docs)
    prompt = f"""基于以下资料回答问题。如果资料中没有答案，请说"抱歉，资料中没有相关信息"。

资料：
{context}

问题：{question}
答案："""

    # 4. LLM 生成
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.choices[0].message.content, top_docs

# 测试
answer, sources = ask("我入职2年了，有几天年假？")
print("回答:", answer)
print("来源:", sources)
```

---

## 今日检查清单

- [ ] 理解 LLM 的三大先天缺陷（知识截止、幻觉、私有知识）
- [ ] 能画出 RAG 的离线索引 + 在线查询完整链路
- [ ] 清楚每个环节的作用和影响
- [ ] 知道 RAG vs 微调 vs Prompt 的适用边界
- [ ] 跑通了 Python 版最简 RAG Demo
- [ ] 能解释为什么"检索"这一步决定了 RAG 的上限

---

## 明天预告（Day 16）

**文档解析 + 文本切块**：用 Apache Tika 解析各类文档，深入 Chunking 策略

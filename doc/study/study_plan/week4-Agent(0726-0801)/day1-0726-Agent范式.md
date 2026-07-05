# Day 22（7/26）：Agent 范式与核心概念

> 阶段：第4周 · Agent + Function Calling
> 主题：理解 Agent 的四种范式和核心循环

---

## 今日目标

1. 理解 Agent 的核心公式：Agent = LLM + 工具 + 记忆 + 规划
2. 掌握 4 种主流 Agent 范式
3. 理解 Agent 循环（Think → Act → Observe）

---

## 第一部分：什么是 Agent

### 一句话定义

**Agent 是能自主使用工具、制定计划、多步执行来完成复杂任务的 LLM 应用。**

### Agent vs 普通 Chat

```
普通 Chat：
  用户："北京天气怎么样？"
  模型：不知道（没有实时信息）

Agent：
  用户："北京天气怎么样？"
  模型思考：需要调用天气工具
  → 调用 get_weather("北京")
  → 收到结果：晴，25°C
  → 回答："北京今天晴天，温度25°C"
```

### Agent 核心四要素

```
Agent = LLM + 工具(Tools) + 记忆(Memory) + 规划(Planning)

LLM     — 大脑，负责理解、推理、决策
Tools    — 手脚，能执行外部操作（查API、写DB、发邮件）
Memory   — 记忆，记住之前的交互和结果
Planning — 规划，复杂任务分解为多步执行
```

---

## 第二部分：Agent 循环

```
        ┌──────────────────────────┐
        │      Agent 主循环         │
        │                          │
        │  用户输入                 │
        │     ↓                    │
        │  Think（思考）            │
        │     ↓                    │
        │  Act（行动）              │
        │     ↓                    │
        │  Observe（观察结果）       │
        │     ↓                    │
        │  需要继续？──Yes──→ Think │
        │     │                    │
        │     No                   │
        │     ↓                    │
        │  返回最终答案             │
        └──────────────────────────┘
```

**Java 类比**：
```
Think  = 分析问题、决定下一步做什么（像写伪代码）
Act    = 调用具体方法（像执行代码）
Observe = 检查返回值（像 Debug 看变量）
```

---

## 第三部分：四种主流 Agent 范式

### 1. ReAct（Reasoning + Acting）

**交替进行推理和行动**，每一步先想再做。

```
用户："查一下北京天气，如果下雨就提醒我带伞"

Step 1:
  Thought: 需要先查天气
  Action: get_weather("北京")
  Observation: {"weather": "雨", "temp": 15}

Step 2:
  Thought: 在下雨，需要提醒带伞
  Action: (无需更多工具调用)
  Answer: "北京今天有雨，15°C，建议带伞"
```

### 2. Plan-and-Execute

**先制定完整计划，再逐步执行**。

```
用户："帮我分析上季度的销售数据并写一份报告"

Plan:
  1. 从数据库查询销售数据
  2. 统计各品类的销售额和增长率
  3. 分析 Top 5 产品
  4. 生成图表
  5. 撰写分析报告
Execute: 按计划逐步执行
```

### 3. Multi-Agent

**多个 Agent 分工协作，各司其职**。

```
研究员 Agent → 搜索资料
写手 Agent   → 撰写报告
审阅 Agent   → 检查质量
```

### 4. Code-as-Action

**用代码生成作为行动**——模型写代码 → 执行代码 → 观察结果。

---

## 第四部分：Agent 能力层级

| 层级 | 能力 | 例子 |
|------|------|------|
| **L1: 单步调用** | 一次调用一个工具 | 查天气 |
| **L2: 多步调用** | 多次调用工具组合 | 查订单→查物流→发通知 |
| **L3: 条件判断** | 根据结果决定下一步 | 查库存→如果缺货→推荐替代品 |
| **L4: 自主规划** | 分解任务+执行+验证 | "帮我做PPT"：搜资料→写大纲→做内容→排版 |

---

## 第五部分：动手——最简 Agent 伪代码

```python
def agent_loop(user_query, tools, max_steps=10):
    messages = [{"role": "user", "content": user_query}]

    for step in range(max_steps):
        response = llm.chat(messages, tools=tools)
        msg = response.message

        if msg.has_tool_calls():
            # 模型要调用工具
            for tool_call in msg.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)

                # 执行工具
                result = execute_tool(func_name, func_args)

                # 把结果加入对话
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                })
        else:
            # 模型给出了最终答案
            return msg.content

    return "达到最大步数限制"
```

---

## 今日检查清单

- [ ] 理解 Agent 和普通 Chat 的本质区别
- [ ] 能解释 Agent = LLM + 工具 + 记忆 + 规划
- [ ] 能画出 Agent 循环流程
- [ ] 理解 4 种 Agent 范式的差异
- [ ] 知道 Agent 的 4 个能力层级

---

## 明天预告（Day 23）

**Function Calling 原理**：OpenAI 工具调用协议、JSON Schema 定义工具、多工具协作

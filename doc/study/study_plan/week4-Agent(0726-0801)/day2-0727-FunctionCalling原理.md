# Day 23（7/27）：Function Calling 原理与协议

> 阶段：第4周 · Agent + Function Calling
> 主题：理解模型如何"调用函数"

---

## 今日目标

1. 理解 Function Calling 的底层协议
2. 学会用 JSON Schema 定义工具
3. 掌握多工具协作的 Prompt 设计

---

## 第一部分：Function Calling 协议

### 工作原理

```
1. 开发者定义工具（函数签名 + 描述）
2. 用户提问时，把工具列表一起发给模型
3. 模型决定：是否需要调用工具？调哪个？传什么参数？
4. 如果模型返回 tool_calls，开发者执行对应函数
5. 把函数结果返回给模型
6. 模型基于结果生成最终回答
```

### 工具定义（JSON Schema）

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "获取指定城市的实时天气信息",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {
          "type": "string",
          "description": "城市名称，如 Beijing、Shanghai"
        },
        "unit": {
          "type": "string",
          "enum": ["celsius", "fahrenheit"],
          "description": "温度单位，默认 celsius"
        }
      },
      "required": ["city"]
    }
  }
}
```

### 工具定义的黄金法则

| 法则 | 说明 | 坏例子 | 好例子 |
|------|------|--------|--------|
| name 要语义化 | 看到名字就知道功能 | `f1()` | `search_customer()` |
| description 要详尽 | 写清楚做什么、何时用 | "查东西" | "根据客户ID查询订单列表和物流状态" |
| 参数描述要具体 | 格式、约束、示例 | `id: string` | `customer_id: "CUS-12345"格式的客户编号` |
| enum 约束取值 | 限制参数的合法值 | `type: string` | `type: "express"\|"standard"\|"economy"` |

---

## 第二部分：多工具定义

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "search_customer",
        "description": "按姓名或手机号搜索客户信息",
        "parameters": {
          "type": "object",
          "properties": {
            "keyword": {"type": "string", "description": "客户姓名或手机号"},
            "search_type": {"type": "string", "enum": ["name", "phone"]}
          },
          "required": ["keyword"]
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "query_orders",
        "description": "查询客户的订单列表，可按状态过滤",
        "parameters": {
          "type": "object",
          "properties": {
            "customer_id": {"type": "string", "description": "客户ID"},
            "status": {"type": "string", "enum": ["all", "pending", "shipped", "completed"]}
          },
          "required": ["customer_id"]
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "track_logistics",
        "description": "根据运单号查询物流跟踪信息",
        "parameters": {
          "type": "object",
          "properties": {
            "tracking_number": {"type": "string", "description": "快递运单号"}
          },
          "required": ["tracking_number"]
        }
      }
    }
  ]
}
```

### 多工具协作场景

```
用户："张三的订单到哪了？"

模型推理：
  1. 需要先找到"张三"这个客户 → search_customer(keyword="张三", type="name")
  2. 拿到 customer_id → query_orders(customer_id="C123", status="all")
  3. 拿到运单号 → track_logistics(tracking_number="SF123456")
  4. 组装回答："张三，您有2个订单。订单#001已签收，订单#002正在派送中..."
```

---

## 第三部分：工具调用的 Token 管理

### 对话中的消息角色

```python
messages = [
    {"role": "system",    "content": "你是客服助手"},
    {"role": "user",      "content": "我的订单到哪了？"},

    # 模型决定调用工具
    {"role": "assistant", "content": None,
     "tool_calls": [{
        "id": "call_001",
        "type": "function",
        "function": {"name": "query_orders", "arguments": '{"customer_id":"C123"}'}
     }]},

    # 工具返回结果
    {"role": "tool", "tool_call_id": "call_001",
     "content": '{"orders":[{"id":"001","status":"运送中","tracking":"SF123"}]}'},

    # 模型继续推理（可能再调工具或直接回答）
    {"role": "assistant", "content": None,
     "tool_calls": [{
        "id": "call_002",
        "function": {"name": "track_logistics", "arguments": '{"tracking_number":"SF123"}'}
     }]},

    {"role": "tool", "tool_call_id": "call_002",
     "content": '{"status":"派送中","location":"北京分拣中心","estimated":"今天18:00前"}'},

    # 模型给出最终回答
    {"role": "assistant", "content": "您的订单#001正在派送中，当前位置在北京分拣中心，预计今天18:00前送达。"}
]
```

**重要**：每次请求都要把完整的 messages 历史发给模型 → Context Window 消耗快 → 需要有效管理。

---

## 第四部分：Python 侧验证

```python
import openai, json

client = openai.OpenAI()

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取城市天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名"}
                },
                "required": ["city"]
            }
        }
    }
]

def agent_loop(query):
    messages = [{"role": "user", "content": query}]

    for _ in range(5):  # 最多5步
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
        )
        msg = resp.choices[0].message

        if msg.tool_calls:
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                print(f"🔧 调用工具: {tc.function.name}({args})")

                # 模拟工具执行
                result = f"{args['city']}：晴，25°C"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result
                })
        else:
            return msg.content

    return "超过步数限制"

print(agent_loop("北京和上海的天气分别怎么样？"))
```

---

## 今日检查清单

- [ ] 理解 Function Calling 的协议流程
- [ ] 会用 JSON Schema 正确定义工具
- [ ] 掌握工具定义的 4 条黄金法则
- [ ] 理解多工具协作的消息格式
- [ ] 跑通了 Python Agent 循环验证
- [ ] 理解为什么 Context Window 在 Agent 场景消耗更快

---

## 明天预告（Day 24）

**Spring AI Function Calling 实现**：用 @Tool 注解定义工具，Java Agent 完整实现

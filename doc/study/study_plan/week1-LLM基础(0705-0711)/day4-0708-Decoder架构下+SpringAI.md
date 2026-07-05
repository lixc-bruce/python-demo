# Day 4（7/8）：Decoder-only 架构（下）+ Spring AI 环境搭建

> 阶段：第1周 · LLM 基础认知 + API 编程
> 主题：完整理解 GPT 架构 + 搭建 Java 开发环境

---

## 今日目标

1. 理解 Multi-Head Attention、LayerNorm、FFN、残差连接
2. 理解 GPT 推理加速的核心：KV Cache
3. 搭建 Spring AI 开发环境
4. 写出第一个 Java 调用 LLM 的 Demo

---

## 第一部分：Decoder-only 架构完整组件

### 一个 Transformer Block 的结构

```
输入 X (seq_len, d_model)
    │
    ├→ Multi-Head Causal Self-Attention
    │       │
    │       └→ + 残差连接 → LayerNorm
    │                          │
    └→ Feed Forward Network     │
            │                   │
            └→ + 残差连接 → LayerNorm → 输出
```

### 1. Multi-Head Attention

**为什么需要多头？** 单头只能关注一种关系，多头可以从不同角度（不同的表示子空间）提取信息。

```
Multi-Head = 多个 Attention 并行计算，然后拼接

head_i = Attention(X @ W_Q_i, X @ W_K_i, X @ W_V_i)
MultiHead = Concat(head_1, ..., head_h) @ W_O

例如 GPT-3: d_model=12288, h=96, 每个头处理 128 维
```

**Numpy 扩展实现**：

```python
def multi_head_causal_attention(X, d_model, d_k, num_heads):
    """多头因果自注意力"""
    seq_len = X.shape[0]

    # 拆分为多个头
    heads_output = []
    for h in range(num_heads):
        W_Q = np.random.randn(d_model, d_k)
        W_K = np.random.randn(d_model, d_k)
        W_V = np.random.randn(d_model, d_k)
        W_O = np.random.randn(d_k, d_k)  # 每个头的输出维度 = d_k

        out, _ = causal_self_attention(X, W_Q, W_K, W_V, W_O, d_k)
        heads_output.append(out)

    # 拼接所有头的输出
    concat = np.concatenate(heads_output, axis=-1)  # (seq_len, d_k*num_heads)
    W_O_final = np.random.randn(d_k * num_heads, d_model)
    return concat @ W_O_final
```

### 2. LayerNorm vs BatchNorm

| | BatchNorm | LayerNorm |
|------|-----------|-----------|
| 归一化维度 | 对 batch 维度（同一特征不同样本） | 对 feature 维度（同一样本不同特征） |
| NLP 适用性 | 差（序列长度不一，batch 统计不稳定） | 好（每个样本独立归一化） |
| Transformer 使用 | ❌ | ✅ |

### 3. Feed Forward Network（FFN）

```
FFN(x) = GELU(x @ W_1 + b_1) @ W_2 + b_2

中间维度通常扩大 4 倍（d_model → 4*d_model → d_model）
例如 GPT-3: 12288 → 49152 → 12288
```

### 4. 残差连接

```
output = LayerNorm(x + Sublayer(x))

为什么重要？
- 缓解梯度消失：给梯度一条"高速公路"
- 让深层网络训练成为可能（Transformer 通常几十层）
```

---

## 第二部分：KV Cache（推理加速核心）

### 问题

自回归生成时，每次预测下一个 token 都要重新计算所有历史 token 的 Attention：

```
Step 1: 计算 [t1]          的 Attention → 输出 t2
Step 2: 计算 [t1, t2]      的 Attention → 输出 t3  ← t1 的 K,V 白算了
Step 3: 计算 [t1, t2, t3]  的 Attention → 输出 t4  ← t1,t2 的 K,V 又白算了
```

### 解决方案

把之前计算的 Key 和 Value 缓存起来：

```python
# 伪代码
kv_cache = {}  # {layer_id: (K, V)}

def generate_with_cache(token_sequence):
    for step in range(max_tokens):
        # 只需计算新 token 的 Q，K，V
        new_Q, new_K, new_V = compute_qkv(token_sequence[-1])

        # 拼接缓存的 K,V
        K = concat(kv_cache['K'], new_K)
        V = concat(kv_cache['V'], new_V)

        # 更新缓存
        kv_cache['K'], kv_cache['V'] = K, V

        # Attention 只需要用 new_Q 对完整的 K,V 计算
        output = attention(new_Q, K, V)
        next_token = sample(output)
        token_sequence.append(next_token)
```

**效果**：第 i 步计算量从 O(i²) 降到 O(i)，推理大幅加速。

---

## 第三部分：Spring AI 环境搭建

### 1. 创建 Spring Boot 项目

```xml
<!-- pom.xml 关键依赖 -->
<dependency>
    <groupId>org.springframework.ai</groupId>
    <artifactId>spring-ai-openai-spring-boot-starter</artifactId>
    <version>1.0.0-M4</version>
</dependency>
```

### 2. 配置 application.yml

```yaml
spring:
  ai:
    openai:
      api-key: ${OPENAI_API_KEY}
      base-url: https://api.openai.com  # 或 DeepSeek / Ollama 地址
      chat:
        options:
          model: gpt-4o
          temperature: 0.7
```

### 3. 第一个 Chat API

```java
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

启动后：`curl -X POST http://localhost:8080/chat -d "你好"`

---

## 今日检查清单

- [ ] 能画出 Transformer Block 的结构图
- [ ] 理解 Multi-Head Attention 为什么比单头好
- [ ] 知道 LayerNorm 和 BatchNorm 的区别及选型原因
- [ ] 理解残差连接的作用
- [ ] 能解释 KV Cache 为什么能加速推理
- [ ] 跑通了 Spring AI 第一个 Chat Demo

---

## 明天预告（Day 5）

**Java 调用多模型 API**：封装 OpenAI、DeepSeek、Ollama 的调用，实现流式输出

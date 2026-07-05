# Day 3（7/7）：Embedding 深入 + Decoder-only 架构（上）

> 阶段：第1周 · LLM 基础认知 + API 编程
> 主题：理解 Embedding 的几何意义 + 手写 Causal Self-Attention

---

## 今日目标

1. 深入理解 Embedding 的数学本质和几何意义
2. 掌握 Token Embedding + Positional Encoding 的组合方式
3. 手写 Causal Self-Attention（numpy 实现）

---

## 第一部分：Embedding 深入

### 什么是 Embedding？

Embedding 层本质上就是一个**查找表（Lookup Table）**：

```python
# Embedding 层 = 一个巨大的矩阵
# shape: (vocab_size, embedding_dim)
# 例如 GPT-3: (50257, 12288)

embedding_matrix = torch.randn(50257, 12288)

# "前向传播"就是查表
token_id = 1234
vector = embedding_matrix[token_id]  # shape: (12288,)
```

**Java 类比**：`Map<Integer, double[]>`，key 是 token ID，value 是向量。

### Token Embedding + Positional Encoding

```
最终输入 = Token Embedding + Positional Encoding

Token Embedding: 这个词"是什么"（语义信息）
Positional Encoding: 这个词"在哪里"（位置信息）

为什么需要位置编码？
Attention 机制本身不关心顺序——"我爱你"和"你爱我"的
Token Embedding 完全一样，不加位置信息就无法区分
```

### 位置编码的两种方案

| 方案 | 原理 | 代表模型 |
|------|------|---------|
| 绝对位置编码（Sinusoidal） | 用 sin/cos 函数生成固定位置向量 | 原始 Transformer、GPT-1 |
| 可学习位置编码 | 位置向量作为参数学习 | GPT-2/3、BERT |
| RoPE（旋转位置编码） | 通过旋转矩阵编码相对位置 | LLaMA、Qwen、GPT-NeoX |

### Embedding 的几何意义

```
余弦相似度：cos(θ) = A·B / (|A| × |B|)

cos_sim("我喜欢编程", "写代码是我的爱好") > 0.85  ← 方向接近
cos_sim("我喜欢编程", "今天天气不错") < 0.3      ← 方向正交

本质：在高维空间中，语义相近的文本指向相似的方向。
```

### 动手：可视化 Embedding 空间

```python
from openai import OpenAI
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

client = OpenAI()

texts = [
    "我喜欢编程", "写代码很有趣", "Python是一门语言",
    "今天天气好", "下雨了", "晴天适合出去玩",
    "苹果很好吃", "香蕉是水果", "我喜欢吃水果",
]

# 获取 embeddings
embeddings = []
for text in texts:
    resp = client.embeddings.create(input=text, model="text-embedding-3-small")
    embeddings.append(resp.data[0].embedding)

# PCA 降维到 2D 可视化
pca = PCA(n_components=2)
reduced = pca.fit_transform(np.array(embeddings))

# 绘图
plt.figure(figsize=(10, 8))
colors = ['red', 'red', 'red', 'blue', 'blue', 'blue', 'green', 'green', 'green']
for i, text in enumerate(texts):
    plt.scatter(reduced[i, 0], reduced[i, 1], c=colors[i])
    plt.annotate(text, (reduced[i, 0], reduced[i, 1]))
plt.title("Embedding 空间可视化（PCA 降维）")
plt.savefig("embedding_viz.png")
print("语义相近的文本在空间中聚集在一起！")
```

---

## 第二部分：Causal Self-Attention 手写实现

### 核心公式

```
Attention(Q, K, V) = softmax(Q × K^T / √d_k + mask) × V

Q = X × W_Q   # Query: 我要找什么
K = X × W_K   # Key:   我有什么标签
V = X × W_V   # Value: 我的实际内容

mask: 下三角为 0，上三角为 -∞（Causal Mask）
  → softmax 之后，上三角的权重为 0
  → 第 i 个 token 只能 attend 到 0~i 的 token
```

### Numpy 实现

```python
import numpy as np

def causal_self_attention(X, W_Q, W_K, W_V, W_O, d_k):
    """
    X: (seq_len, d_model)
    W_Q, W_K, W_V: (d_model, d_k)
    W_O: (d_k, d_model)
    """
    seq_len = X.shape[0]

    Q = X @ W_Q  # (seq_len, d_k)
    K = X @ W_K
    V = X @ W_V

    # Scaled dot-product attention
    scores = Q @ K.T / np.sqrt(d_k)  # (seq_len, seq_len)

    # Causal mask: 下三角保留，上三角设为 -inf
    mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
    scores = scores + mask

    # Softmax
    attn_weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)

    # Weighted sum
    output = attn_weights @ V @ W_O
    return output, attn_weights

# 测试
seq_len, d_model, d_k = 4, 8, 4
np.random.seed(42)
X = np.random.randn(seq_len, d_model)
W_Q = np.random.randn(d_model, d_k)
W_K = np.random.randn(d_model, d_k)
W_V = np.random.randn(d_model, d_k)
W_O = np.random.randn(d_k, d_model)

output, attn_weights = causal_self_attention(X, W_Q, W_K, W_V, W_O, d_k)

print("Attention Weights (每行和为1):")
print(np.round(attn_weights, 3))
print("\n验证 causal mask（上三角应为0）:")
print(np.allclose(attn_weights, np.tril(attn_weights)))
print(f"\n输出 shape: {output.shape}")  # (4, 8)

# 可视化 attention 矩阵
import matplotlib.pyplot as plt
plt.imshow(attn_weights, cmap='Blues')
plt.colorbar()
plt.title("Causal Self-Attention Weights")
plt.xlabel("Key position")
plt.ylabel("Query position")
plt.savefig("causal_attention.png")
```

---

## 思考题

1. 如果去掉 Causal Mask，会有什么后果？（模型"看到未来"）
2. 为什么 Attention 公式里要除以 `√d_k`？（防止点积过大导致 softmax 梯度消失）
3. Positional Encoding 如果用随机初始化（可学习）有什么优缺点？

---

## 今日检查清单

- [ ] 能解释 Embedding 的本质（查找表 + 训练得到）
- [ ] 理解 Token Embedding 和 Positional Encoding 为什么需要相加
- [ ] 知道至少两种位置编码方案及其区别
- [ ] 能手写 Causal Self-Attention 的前向传播
- [ ] 理解 Causal Mask 的作用和实现方式
- [ ] 跑通了 Embedding PCA 可视化实验
- [ ] 跑通了 Causal Self-Attention numpy 实现

---

## 明天预告（Day 4）

**Decoder-only 架构（下）**：Multi-Head Attention、LayerNorm、FFN、残差连接 + Spring AI 环境搭建

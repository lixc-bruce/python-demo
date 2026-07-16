# Day 2（7/6）：Tokenization 深入

> 阶段：第1周 · LLM 基础认知 + API 编程
> 主题：搞懂模型如何"阅读"文本

---

## 今日目标

1. 理解 BPE（Byte Pair Encoding）算法原理
2. 掌握 tokenizer 的关键概念（vocab_size、special tokens、padding/truncation）
3. 动手对比不同 tokenizer 的分词差异

---

## 第一部分：BPE 算法原理

### 为什么需要分词算法？

计算机无法直接理解文本，必须转换成数字。最简单的做法是"一个字一个 ID"或"一个词一个 ID"，但都有问题：

| 方案  | 问题                               |
| --- | -------------------------------- |
| 按字分 | 序列太长，1 个常见词变成多个 token            |
| 按词分 | 词表太大，生僻词是 OOV（Out of Vocabulary） |

**BPE 折中方案**：常见词完整保留，生僻词拆成子词（subword）。

### BPE 算法步骤

```
训练阶段（在大语料上）：
1. 初始化：每个字符是一个 token，词表 = 所有字符
2. 统计：找出出现频率最高的相邻 token 对
3. 合并：将那对 token 合并为新 token 加入词表
4. 重复 2-3，直到词表达到目标大小（如 GPT-4 的 100,000）

编码阶段：
将文本按词表拆分，优先用长 token
"人工智能" → ["人工", "智能"]（如果词表有这两个子词）
```

### 手动模拟 BPE

```
语料: "low lower lowest"

Step 1: 初始词表 {l, o, w, e, r, s, t, _}  (_ 表示空格)
Step 2: 最高频对 "l"+"o" → 合并为 "lo"
Step 3: 最高频对 "lo"+"w" → 合并为 "low"
Step 4: 最高频对 "e"+"r" → 合并为 "er"
...最终词表包含: low, er, est, ...
```

---

## 第二部分：关键概念

### vocab_size（词表大小）

| 模型                  | vocab_size | 说明                      |
| ------------------- | ---------- | ----------------------- |
| GPT-2               | ~50,000    |                         |
| GPT-3.5 (p50k_base) | ~50,000    |                         |
| GPT-4 (cl100k_base) | ~100,000   | 更大词表 = 更高压缩率            |
| LLaMA               | ~32,000    | SentencePiece tokenizer |

词表越大，并且词表的变大 是因为插入了更多多字符词条，token才能覆盖更多的字符，如果只是单纯的单词条扩容，并不会实现如此的效果
**trade-off**：词表越大 → 每个 token 覆盖更多字符 → 同样文本 token 更少，但 embedding 层参数更大。

### Special Tokens

```
<|endoftext|>   — 文本结束标记
<|im_start|>    — 对话开始
<|im_end|>      — 对话结束
<PAD>           — 填充标记（batch 内对齐长度）
<UNK>           — 未知词（BBPE 下几乎不存在）
```

### Padding & Truncation

```
max_length = 10

文本A (3 tokens): [1, 2, 3] → pad 到 [1, 2, 3, 0, 0, 0, 0, 0, 0, 0]
文本B (15 tokens): [1,2,3,...,15] → 截断到 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
```



### 一个汉字到底对应几个Token？

1. 汉字在模型的词表中， 一个汉字对应一个token
2. 汉字不在词表中，一个中文汉字会被编码为3个UTF-8字节，会被拆分成3个独立的token
3. 多个常用汉字组成词语被提前放入词表中，多个汉字组成一个token

---

## 第三部分：动手实验

### 实验一：GPT-4 vs GPT-3.5 tokenizer 对比

```python
import tiktoken

enc_4 = tiktoken.encoding_for_model("gpt-4")
enc_35 = tiktoken.encoding_for_model("gpt-3.5-turbo")

test_texts = [
    "人工智能",
    "Hello world",
    "机器学习是人工智能的一个分支",
    "Machine learning is a branch of artificial intelligence",
]

for text in test_texts:
    t4 = enc_4.encode(text)
    t35 = enc_35.encode(text)
    lang = "中文" if any( <= c <= '\u9fff' for c in text) else "英文"
    print(f"[{lang}] {text}")
    print(f"  GPT-4:   {len(t4):>3} tokens → {[enc_4.decode([t]) for t in t4]}")
    print(f"  GPT-3.5: {len(t35):>3} tokens → {[enc_35.decode([t]) for t in t35]}")
    print()
```

### 实验二：中英文 token 效率对比

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4")

# 同一含义的中英文
pairs = [
    ("人工智能正在改变世界", "Artificial intelligence is changing the world"),
    ("我喜欢学习编程", "I love learning programming"),
    ("今天天气真好", "The weather is really nice today"),
]

for cn, en in pairs:
    cn_tokens = len(enc.encode(cn))
    en_tokens = len(enc.encode(en))
    print(f"中文: {cn} ({len(cn)}字 → {cn_tokens} tokens, 效率: {cn_tokens/len(cn):.1f} token/字)")
    print(f"英文: {en} ({len(en)}字 → {en_tokens} tokens, 效率: {en_tokens/len(en):.1f} token/字)")
    print(f"中文多用了 {cn_tokens/en_tokens:.1f}x 的 token\n")
```

### 实验三：HuggingFace tokenizer

```python
from transformers import AutoTokenizer

# 加载 Qwen tokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

text = "人工智能正在改变世界"
tokens = tokenizer.tokenize(text)
ids = tokenizer.encode(text)

print(f"原文: {text}")
print(f"Tokens: {tokens}")
print(f"Token IDs: {ids}")
print(f"解码验证: {tokenizer.decode(ids)}")
```

---

## 思考题

1. 为什么中文的 token 效率通常低于英文？（提示：英文天然空格分词）
2. vocab_size 从 50k 扩大到 100k 有什么利弊？
3. BPE 和 BBPE（Byte-level BPE）有什么区别？为什么 GPT-4 用 BBPE？

---

## 今日检查清单

- [ ] 能手写模拟 BPE 算法的合并过程
- [ ] 理解 vocab_size 的 trade-off
- [ ] 知道 special tokens 的作用
- [ ] 跑通了 GPT-4 vs GPT-3.5 tokenizer 对比实验
- [ ] 能解释中英文 token 效率差异的原因

---

## 明天预告（Day 3）

**Embedding 深入**：Token Embedding + Positional Encoding、上下文相关 vs 上下文无关、余弦相似度的几何意义

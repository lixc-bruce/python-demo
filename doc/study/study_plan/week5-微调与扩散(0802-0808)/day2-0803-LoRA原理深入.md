# Day 30（8/3）：LoRA 原理深入

> 阶段：第5周 · 模型微调 + 扩散模型
> 主题：低秩分解数学直觉 + 参数配置实战

---

## 今日目标

1. 深入理解 LoRA 的低秩分解原理
2. 掌握 rank、alpha、target_modules 等超参配置
3. 学会用 Java 生成微调训练数据

---

## 第一部分：低秩分解的数学直觉

### 矩阵的"秩"

```
一个矩阵的秩 = 信息量的"维度"

满秩矩阵（秩高）：信息丰富，但参数多
低秩矩阵（秩低）：信息压缩，参数少

关键洞察：
"微调需要学习的变化"天然是低秩的——
模型从"通用语言理解"变成"客服语气"
这个变化的"自由度"其实很小
```

### B·A 分解

```
原始需要训练 4096×4096 = 16M 参数

LoRA 方案：
  W_new = W_frozen + B(4096×16) · A(16×4096)
  可训练参数：4096×16 + 16×4096 = 131K

压缩比：16M / 131K = 122x！

直觉：
  不需要在 4096 维空间里调整每个方向
  只需要在 16 个"最重要的方向"上调整
```

---

## 第二部分：超参配置

### rank (r) 的选择

```python
# rank 控制 LoRA 的"表达能力"
# r 越大 → 可学习的模式越多 → 但参数更多、容易过拟合

经验值：
  简单任务（分类）: r = 4-8
  中等任务（指令微调）: r = 8-16
  复杂任务（风格迁移）: r = 16-64
  不确定时: r = 8（最稳的选择）
```

### lora_alpha

```python
# alpha 是 scaling factor，控制 LoRA 增量的"强度"
# 实际缩放系数 = alpha / r

常见配置：
  r=8,  alpha=16  → 缩放系数 2.0
  r=8,  alpha=32  → 缩放系数 4.0
  r=16, alpha=32  → 缩放系数 2.0

alpha 越大 → LoRA 的影响越强
通常设 alpha = 2*r 或 4*r
```

### target_modules

```python
# 需要给哪些权重矩阵加 LoRA？
# 最常用：Attention 的 Q 和 V 投影

常见配置：
  # 最小（参数最少）
  target_modules = ["q_proj", "v_proj"]

  # 推荐（性价比最高）
  target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

  # 完整（效果最好，参数最多）
  target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]
```

---

## 第三部分：用 Java 生成训练数据

### 场景：客服意图分类

```java
public class TrainingDataGenerator {

    // 意图模板
    static Map<String, List<String>> INTENT_TEMPLATES = Map.of(
        "售后", List.of(
            "商品坏了怎么退",
            "收到的货有质量问题",
            "要退货退款",
            "换货流程是什么",
            "商品和描述不符"
        ),
        "咨询", List.of(
            "这个多少钱",
            "有没有优惠券",
            "什么时候发货",
            "支持货到付款吗",
            "有XX颜色吗"
        ),
        "投诉", List.of(
            "发货太慢了",
            "客服态度很差",
            "我要投诉快递员",
            "物流一直不更新"
        )
    );

    public static void main(String[] args) {
        List<String> lines = new ArrayList<>();

        for (var entry : INTENT_TEMPLATES.entrySet()) {
            String intent = entry.getKey();
            for (String text : entry.getValue()) {
                String json = String.format(
                    "{\"instruction\":\"判分类别\",\"input\":\"%s\",\"output\":\"%s\"}",
                    text, intent);
                lines.add(json);
            }
        }

        // 写入 JSONL
        Files.write(Path.of("training_data.jsonl"), lines);
        System.out.println("生成 " + lines.size() + " 条训练数据");
    }
}
```

### 数据增强（用 LLM 扩充）

```java
public List<String> augmentWithLLM(String baseExample) {
    String prompt = """
        基于以下客服对话示例，生成 5 个表达方式不同但意图相同的变体。
        保持自然的对话语气。

        原示例: %s

        生成变体（JSON 数组格式）:""".formatted(baseExample);

    String result = llmClient.chatForEntity("deepseek", prompt, String[].class);
    // 用 DeepSeek 便宜，批量扩充不心疼
    return Arrays.asList(result);
}
```

---

## 第四部分：训练超参速查

```python
training_args = TrainingArguments(
    output_dir="./lora_output",

    # 核心超参
    num_train_epochs=3,              # 训练轮数：2-5
    per_device_train_batch_size=4,   # 批次大小：受显存限制
    gradient_accumulation_steps=4,   # 梯度累积：等效增大 batch
    learning_rate=2e-4,              # 学习率：LoRA 用 1e-4 ~ 5e-4

    # 显存优化
    fp16=True,                       # 混合精度训练
    gradient_checkpointing=True,     # 用时间换显存

    # 保存策略
    save_strategy="epoch",           # 每个 epoch 保存一次
    logging_steps=10,                # 每 10 步记录一次 Loss

    # 优化器
    optim="paged_adamw_8bit",        # QLoRA 推荐
)
```

---

## 今日检查清单

- [ ] 理解低秩分解为什么在微调中有效
- [ ] 知道 rank 越大 → 表达能力越强，但也越容易过拟合
- [ ] 理解 alpha 的 scaling 作用（alpha/r）
- [ ] 知道 target_modules 的常见配置
- [ ] 用 Java 生成了训练数据 JSONL

---

## 明天预告（Day 31）

**HuggingFace 微调实操**：在 Colab 上用 QLoRA 微调 Qwen2.5

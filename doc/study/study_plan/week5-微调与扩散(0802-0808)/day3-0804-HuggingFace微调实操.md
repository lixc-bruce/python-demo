# Day 31（8/4）：HuggingFace 微调实操

> 阶段：第5周 · 模型微调 + 扩散模型
> 主题：在 Colab 上完成一次完整的 LoRA 微调

---

## 今日目标

1. 在 Google Colab 上跑通 QLoRA 微调全流程
2. 加载模型 → 配置 LoRA → 训练 → 保存
3. 对比微调前后的输出效果

---

## 第一部分：Colab 环境准备

### Notebook 第一步：安装依赖

```python
# Cell 1: 安装
!pip install -q transformers peft accelerate bitsandbytes datasets trl

# 检查 GPU
!nvidia-smi
# 期望看到 T4（免费）/ V100 / A100
```

### 加载模型（4-bit 量化）

```python
# Cell 2: 加载模型
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)

model_name = "Qwen/Qwen2.5-1.5B-Instruct"  # 小模型，练习用

# 4-bit 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print(f"模型加载完成，显存: {torch.cuda.memory_allocated()/1e9:.1f}GB")
```

---

## 第二部分：LoRA 配置 + 训练

```python
# Cell 3: LoRA 配置
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 准备模型（QLoRA 需要）
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,                     # rank
    lora_alpha=32,           # scaling
    lora_dropout=0.1,        # dropout 防过拟合
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 期望输出: trainable params: ~1-5M || all params: ~1.5B || trainable%: ~0.2%
```

### 准备训练数据

```python
# Cell 4: 数据准备
from datasets import Dataset

# 你的训练数据（前面用 Java 生成的 JSONL）
training_data = [
    {"instruction": "判分类别", "input": "商品坏了怎么退", "output": "售后"},
    {"instruction": "判分类别", "input": "这个多少钱", "output": "咨询"},
    {"instruction": "判分类别", "input": "发货太慢了", "output": "投诉"},
    # ... 更多数据
]

def format_instruction(example):
    return {
        "text": f"""### Instruction:
{example['instruction']}

### Input:
{example['input']}

### Response:
{example['output']}"""
    }

dataset = Dataset.from_list(training_data)
dataset = dataset.map(format_instruction)

# 分词
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True)
```

---

## 第三部分：开始训练

```python
# Cell 5: 训练
from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./qwen-lora-customer-service",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=5,
    save_strategy="epoch",
    report_to="none",  # 不上报 wandb
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

trainer.train()

# 保存 LoRA 权重
model.save_pretrained("./lora-adapter")
tokenizer.save_pretrained("./lora-adapter")
print("训练完成！")
```

---

## 第四部分：验证效果

```python
# Cell 6: 加载并测试
from peft import PeftModel

# 加载基础模型
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
)

# 加载 LoRA adapter
model = PeftModel.from_pretrained(base_model, "./lora-adapter")

def test(instruction, input_text):
    prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        temperature=0.1,
        do_sample=True,
    )
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result.split("### Response:\n")[-1].strip()

# 对比测试
test_cases = [
    ("判分类别", "收到的货坏了"),
    ("判分类别", "有没有优惠"),
    ("判分类别", "物流太慢了"),
]

print("=== 微调前（原始模型）===")
# 加载原始模型测试...
# [预期] 输出不稳定，可能是一长串解释而不是简短分类

print("\n=== 微调后 ===")
for instruction, input_text in test_cases:
    print(f"输入: {input_text} → 输出: {test(instruction, input_text)}")
# [预期] 输出稳定的分类结果：售后 / 咨询 / 投诉
```

---

## 第五部分：导出与合并

```python
# Cell 7: 合并 LoRA 权重到基础模型
model = model.merge_and_unload()
model.save_pretrained("./merged-model")
tokenizer.save_pretrained("./merged-model")

# 转换为 GGUF 格式（供 Ollama 使用）
# 需要 llama.cpp 工具
# python convert.py ./merged-model --outfile model.gguf
```

---

## 今日检查清单

- [ ] Colab GPU 环境可用（T4 即可）
- [ ] 成功加载 Qwen2.5-1.5B（4-bit 量化）
- [ ] LoRA 配置正确，可训练参数 < 1%
- [ ] 训练完成，Loss 收敛
- [ ] 对比微调前后，效果有明显提升
- [ ] 保存了 LoRA adapter

---

## 明天预告（Day 32）

**模型部署**：Ollama 本地部署 + vLLM 高性能推理 + Java 侧对接

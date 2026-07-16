import tiktoken
"""
  背景补充：OpenAI 的模型分词器主要分两代：
  - r50k_base — 用于 GPT-3 早期模型（如 davinci、text-davinci-003）
  - cl100k_base — 用于 GPT-3.5-turbo、GPT-4、ChatGPT 等所有后续模型

  
"""
enc_4 = tiktoken.encoding_for_model("gpt-4")
enc_35 = tiktoken.encoding_for_model("gpt-3.5-turbo")


test_texts=[
    "人工智能",
    "Hello World",
    "机器学习是人工智能的一个分支",
    "Machine learning is a branch of artificial intelligence "
]
#:>3 是格式说明符   Python f-string 格式化语法：>表示右对齐，3 代表占用宽度为固定3个字符
for text in test_texts:
    t4 = enc_4.encode(text)
    t35 = enc_35.encode(text)
    lang = "中文" if any('\u4e00' <= c <= '\u9fff' for c in text) else "英文"
    print(f"[{lang}] {text}")
    print(f" GPT-4: {len(t4):>3} tokens->{[enc_4.decode([t]) for t in t4 ]}" )
    print(f" GPT-3.5: {len(t35):>3} tokens->{[enc_35.decode([t]) for t in t35]}")
    print()
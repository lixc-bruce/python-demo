import os
#设置国内镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 2. 关闭Windows软链接冗余警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
"""
HuggingFace tokenizer
"""
#这行代码会引入torch包，此包非常大，可能会重建索引 疯狂gc导致电脑卡顿，pycharm卡死
# from transformers import AutoTokenizer

tokenizer =  AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

text = "人工智能正在改变世界"

token = tokenizer.tokenize(text)

ids = tokenizer.encode(text)

print(f"原文：{text}")

print(f"token: {token}")

print(f"ids: {ids}")

print(f"解码验证：{tokenizer.decode(ids)}")

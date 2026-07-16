"""
中英文分词效率对比
"""

import tiktoken

enc =  tiktoken.encoding_for_model("gpt-4")

import tiktoken

enc = tiktoken.encoding_for_model("gpt-4")

# 同一含义的中英文
pairs = [
    ("人工智能正在改变世界", "Artificial intelligence is changing the world"),
    ("我喜欢学习编程", "I love learning programming"),
    ("今天天气真好", "The weather is really nice today"),
]

for  cn ,en in pairs:
    cn_tokens = len( enc.encode(cn))
    en_tokens = len(enc.encode(en))
    print(f"中文：{cn} （{len(cn)}字->{cn_tokens} tokens,效率：{cn_tokens / len(cn):.1f} token/字）")
    print(f"英文：{en} （{len(en)}字->{en_tokens} tokens,效率：{en_tokens / len(en):.1f} token/字）")
    print(f"中文比英文多用了 {cn_tokens/en_tokens:.1f}x的token \n")
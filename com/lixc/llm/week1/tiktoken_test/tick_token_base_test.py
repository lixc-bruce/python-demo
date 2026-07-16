"""
基础分词示例
"""

import tiktoken

#gpt-3.5-turbo / gpt-4 / gpt-4-turbo 全部绑定编码：cl100k_base，词表总量 100256 个 token 条目。
enc =  tiktoken.encoding_for_model("gpt-4")  # 按照模型名称匹配
# enc = tiktoken.get_encoding("cl100k_base")   直接指定编码名称

texts = "我爱人工智能"

token_ids = enc.encode(texts)
token_count =  len(token_ids)
orign_text =  enc.decode(token_ids)


print("token 列表：",token_ids)
print("token 数量",token_count)
print("还原文本：",orign_text)
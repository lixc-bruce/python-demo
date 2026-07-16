import tiktoken  #OpenAI 官方的token计数库


enc = tiktoken.encoding_for_model("gpt-4")  #获取GPT-4对应的编码器

sentences = [
    "人工智能正在改变世界",
    "我喜欢学习编程",
    "Artificial intelligence is changing the world"
]


for s in sentences:
    """
    把文本编码为token ID 列表 ==> 转换为 [16354, 42898, 254, 23090, 118, 100178, 244, 250]  这种格式；  每个整数对应 GPT-4 词表里的一个 token。
    这些 token ID 就是最终喂给 GPT 模型的输入。输入的不是原始文字，而是这串整数序列。API 按 token 数量计费，所以这个转换直接决定了你的调用成本。
    """
    token = enc.encode(s)


    """
     在 f-string（f"..."）内部，{} 内的表达式会被求值并替换成结果
     [...] 就是普通的 Python 列表，表示一个 list：
    """
    lang = "中文" if any('\u4e00' <= c <= '\u9fff' for c in s) else "英文"
    print(f"[{lang}]",{s})
    print(f" 字符数：{len(s)} ,token数:{len(token)},比例：{len(token) / len(s):.2f}")
    print(f"解码：{[enc.decode([t])for t in token]}")
import ollama

## 流式输出以及结果过打印
# stream  =  ollama.chat(
#     model = "qwen2.5:3b",
#     messages = [
#         {"role":"system","content":"你是专业助手，回答简洁"},
#         {"role":"user","content":"介绍一下大模型未来的发展趋势，内存条是否会被淘汰？"}
#     ],
#     stream=True  # 开启流式
#
# )
# # 逐块打印返回内容
# for chunk in stream:
#     if chunk["message"]["content"]:
#         print(chunk["message"]["content"], end="", flush=True)
# print("\n")



## 简单输出
res =  ollama.chat(
    model = "qwen2.5:3b",
    messages = [{"role":"user","content":"hello world"}],
options = {
    "temperature": 0.7,  # 随机性 0~1，越低越确定
    "top_p": 0.9,
    "num_ctx": 4096,  # 上下文窗口大小
    "num_predict": 512  # 最大输出token
}

)
print(res["message"]["content"])



##  仅文本输出，没有角色控制
# res = ollama.generate(
#     model = "qwen2.5:3b",
#     prompt = "解释什么是大模型上下文窗口"
# )
# print(res["response"])

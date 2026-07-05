import os
from openai import OpenAI


client = OpenAI(
    api_key=os.environ.get("ARK_API_KEY"),  #放到用户变量或者系统变量中都可以，设置完成后 需要关闭idea重新打开才能生效。
    # api_key="ark-2774fe82-00f2-4f77-bcec-61ed3090205e-57e6e",
    base_url="https://ark.cn-beijing.volces.com/api/v3",
)

responses =  client.chat.completions.create(
    model="deepseek-v4-pro-260425",   #模型id 不是模型名称
    messages = [
        {"role":"system","content":"You are a helpful assistant."},
        {"role":"user","content":"hello"}
    ],
    stream=False,
    reasoning_effort="high",
    extra_body={"thinking":{"type":"enabled"}}
)

print(responses.choices[0].message.content)
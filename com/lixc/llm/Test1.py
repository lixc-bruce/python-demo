import os
import  openai
from openai import OpenAI
from volcenginesdkarkruntime import Ark


# 核心三处修改，原版OpenAI文档只有api_key一行
client = Ark(
    # 这里填你的deepseek sk-密钥
    api_key="ark-2774fe82-00f2-4f77-bcec-61ed3090205e-57e6e",
    # 必须加这行，指向deepseek服务器（关键！不加会报错401）
    timeout=1800,

)

resp = client.chat.completions.create(
    model="deepseek-v4-pro-260425",
    messages=[
        {"role": "user", "content": "北京市昌平区中东路121号院  明天天气如何？"}
    ],
    thinking={
        "type": "disabled"  # 默认行为，不使用深度思考能力,
        # "type": "enabled" # 使用深度思考能力
    },
)

print(resp)

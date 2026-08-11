import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# print(f'''你配置的api key 是:{os.getenv("OPENAI_API_KEY")[:5] + "*" * 5}''')

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_URL"),
)


##基础对话调用
def get_response_self(prompt):
    response = client.chat.completions.create(
        model="deepseek-v4-pro-260425",
        messages=[
            {"role": "system", "content": "你负责教育内容开发公司的答疑，你的名字叫公司小蜜，你要回答同事们的问题。"},
            {"role": "user", "content": prompt},
        ]
    )
    return response.choices[0].message.content


##基础对话调用
def get_response(prompt):
    response = client.chat.completions.create(
        model="deepseek-v4-pro-260425",
        messages=prompt
    )
    return response.choices[0].message.content


# response = get_response("我们公司项目管理应该用什么工具?")
# print(response)


##多轮对话实现
"""
实现多轮对话的核心是维护一个 messages 数组。每一轮对话都需要将用户的最新提问和模型的回复追加到此数组中，并将其作为下一次请求的输入。
多轮对话会带来巨大的 Token 消耗，且容易超出大模型上下文最大长度导致报错。以下策略可帮助您有效管理上下文与控制成本。

1. 上下文管理
messages 数组会随对话轮次增加而变长，最终可能超出模型的 Token 限制。建议参考以下内容，在对话过程中管理上下文长度。

1.1. 上下文截断
当对话历史过长时，保留最近的 N 轮对话历史。该方式实现简单，但会丢失较早的对话信息。

1.2. 滚动摘要
为了在不丢失核心信息的前提下动态压缩对话历史，控制上下文长度，可随着对话的进行对上下文进行摘要：

a. 对话历史达到一定长度（如上下文长度最大值的 70%）时，将对话历史中较早的部分（如前一半）提取出来，发起独立 API 调用使大模型对这部分内容生成“记忆摘要”；

b. 构建下一次请求时，用“记忆摘要”替换冗长的对话历史，并拼接最近的几轮对话。

1.3. 向量化召回
滚动摘要会丢失部分信息，为了使模型可以从海量对话历史中“回忆”起相关信息，可将对话管理从“线性传递”转变为“按需检索”：

a. 每轮对话结束后，将该轮对话存入向量数据库；

b. 用户提问时，通过相似度检索相关对话记录；

c. 将检索到的对话记录与最近的用户输入拼接后输入大模型。  

2. 成本控制
输入 Token 数会随着对话轮数增加，显著增加使用成本，以下成本管理策略供您参考。

2.1. 减少输入 Token
通过上文介绍的上下文管理策略减少输入 Token，降低成本。

2.2. 使用支持上下文缓存的模型
发起多轮对话请求时，messages 部分会重复计算并计费。阿里云百炼对qwen-max、qwen-plus等模型提供了上下文缓存功能，可以降低使用成本并提升响应速度，建议优先使用支持上下文缓存的模型。

上下文缓存功能自动开启，无需修改代码。

多轮对话历史会占用上下文窗口的时间，如果对话轮次过多，可能需要对历史消息进行截断或者摘要处理
在生产环境中，通常需要将对话历史持久化到存储（如数据库或者向量数据库），以支持用户跨会话的多轮对话体验
"""


def multi_turn_chat():
    # 初始化对话历史
    conversation_history = [
        # system角色不是必须的
        # {"role": "system", "content": "你负责教育内容开发公司的答疑，你的名字叫公司小蜜，你要回答同事们的问题。"}
    ]

    # 模拟多轮对话
    user_questions = [
        "推荐一部关于太空探索的科幻电影。",
        "这部电影的导演是谁？"
    ]

    for question in user_questions:
        print(f"👤 用户：{question}")
        # 将用户问题添加到对话历史
        conversation_history.append({"role": "user", "content": question})
        # 调用大模型获取回复
        assistant_message = get_response(conversation_history)
        print(f"🤖 小蜜：{assistant_message}\n")
        conversation_history.append({"role": "assistant", "content": assistant_message})


# multi_turn_chat()


def get_llm_stream_response(user_prompt, system_prompt, temperature, top_p):
    response = client.chat.completions.create(
        model="deepseek-v4-pro-260425",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature =  temperature,
        top_p = top_p,
        stream = True
    )
    for chunck in response:
        yield chunck.choices[0].delta.content

def print_llm_stream_response(user_prompt, system_prompt, tempeature=0.7, top_p=0.8,iterations=3):
    for i in range(iterations):
        print(f"输出 {i+1} : ",end="")
        #防止限流，增加延迟
        time.sleep(1)
        response=get_llm_stream_response(user_prompt, system_prompt, tempeature, top_p)
        outputContent=''
        for chunk in response:
            if chunk is not None:
                outputContent += chunk
        print(outputContent)
#调用方法进行测试：
"""
是不是每个模型的tempeature都不一样？
temperature 越高 生成的数据越具有多样性和变化性
"""
# print_llm_stream_response(user_prompt="马也可以叫做",system_prompt="请帮我续写内容，字数要求是4个汉字以内",tempeature=0)
# print_llm_stream_response(user_prompt="马也可以叫做",system_prompt="请帮我续写内容，字数要求是4个汉字以内",tempeature=1.9)



"""
top_p值对大模型生成内容的影响可总结为：
- 值越大 ：候选范围越广，内容更多样化，适合创意写作、诗歌生成等场景。
- 值越小 ：候选范围越窄，输出更稳定，适合新闻初稿、代码生成等需要明确答案的场景。
- 极小值（如 0.0001）：理论上模型只选择概率最高的 Token，输出非常稳定。但实际上，由于分布式系统、模型输出的额外调整等因素可能引入的微小随机性，仍无法保证每次输出完全一致。


下面体验top_p的效果。通过调整top_p值，对同一问题提问10次，观察回答内容的波动情况。
"""
print_llm_stream_response(user_prompt="为一款智能游戏手机取名，可以是",system_prompt="请帮我取名，字数要求是4个汉字以内",top_p=0.001)
print("=============================================================")
print_llm_stream_response(user_prompt="为一款智能游戏手机取名，可以是",system_prompt="请帮我取名，字数要求是4个汉字以内",top_p=0.8)

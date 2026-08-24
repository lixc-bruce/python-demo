from llama_index.core import StorageContext, load_index_from_storage, PromptTemplate
from dotenv import load_dotenv
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.chat_engine import CondenseQuestionChatEngine
from llama_index.embeddings.dashscope import DashScopeEmbedding

import os

from llama_index.llms.openai_like import OpenAILike

load_dotenv()
storage_context = StorageContext.from_defaults(persist_dir="knowledge_base/test")

embed_model = DashScopeEmbedding(
    model_name=os.getenv("DASHSCOPE_TEXT_EMBEDDING_MODEL"),
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
)

index = load_index_from_storage(
    storage_context,
    embed_model = embed_model)


# 定义问题改写的提示词模板
custom_prompt = PromptTemplate(
    """
    给定一段对话历史（人类与助手之间）和人类的后续问题，
    请将该问题改写为一个独立的问题，包含对话中所有相关的上下文信息。

    <对话历史>
    {chat_history}

    <后续问题>
    {question}

    <改写后的独立问题>
"""
)
#模拟历史对话信息
custom_chat_history =[
    ChatMessage(role=MessageRole.USER,content = "内容开发工程师有哪些细分类型?"),
    ChatMessage(role=MessageRole.ASSISTANT,content = "内容开发工程师是综合性技术岗位。")
]


llm=OpenAILike(
        model=os.getenv("MODEL_CHAT_ID"),
        api_base=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
        is_chat_model=True
    )

#创建查询引擎
query_engine = index.as_query_engine(
    streaming=True,
    llm=llm,
)


#创建支持多轮对话的查询引擎
chat_engine = CondenseQuestionChatEngine.from_defaults(
    query_engine=query_engine,
    chat_history=custom_chat_history,
    condense_question_prompt=custom_prompt,
    llm=llm,
    is_chat_model=True,
    verbose=True
)


# 提问时只说「核心职责是什么」，不提及「内容开发工程师」
streaming_response = chat_engine.stream_chat("核心职责是什么？")

for token in streaming_response.response_gen:
    print(token, end="")
"""
CondenseQuestionChatEngine 会自动管理对话历史，你也可以通过 `chat_engine.chat_history` 查看当前的对话记录。
设置 `verbose=True` 可以看到改写后的问题，便于调试和理解系统的工作过程
"""
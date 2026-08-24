from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.llms.openai_like import OpenAILike
from dotenv import load_dotenv
import os
load_dotenv()

storage_context = StorageContext.from_defaults(persist_dir="knowledge_base/test")


embed_model = DashScopeEmbedding(
    model_name=os.getenv("DASHSCOPE_TEXT_EMBEDDING_MODEL"),
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
)

index = load_index_from_storage(
    storage_context=storage_context,
    embed_model=embed_model
)
print("成功从本地路径加载索引")
query_engine = index.as_query_engine(
    streaming=True,
    llm=OpenAILike(
        model=os.getenv("MODEL_CHAT_ID"),
        api_base=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
        is_chat_model=True
    )
)
print("正在生成回复")
streaming_response =query_engine.query(""
                                       ""
                                       "?")
print("回答是：")
streaming_response.print_response_stream()

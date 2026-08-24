from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.llms.openai_like import OpenAILike
from dotenv import load_dotenv

load_dotenv()
import os

os.environ["LLAMA_INDEX_DISABLE_NLTK"] = "1"

import logging

logging.basicConfig(level=logging.ERROR)

print("正在解析文件")
## LlamaIndex提供了SimpleDirectoryReader方法，可以直接将指定文件夹中的文件加载为document对象，对应着解析过程
documents = SimpleDirectoryReader("./docs", required_exts=[".pdf", ".docx", ".md"]).load_data()

print("正在创建索引")
embed_model = DashScopeEmbedding(
    model_name=os.getenv("DASHSCOPE_TEXT_EMBEDDING_MODEL"),
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
)
index = VectorStoreIndex.from_documents(
    documents,
    # 指定embedding 模型  DashScopeEmbedding 是llama_index为了集成阿里云的百炼文本向量模型专门编写的一个上层接口类
    # 底层调用的仍然是百炼的dashscope SDK，只能用ali的模型
    embed_model=embed_model
)

print("将索引保存为本地文件")
index.storage_context.persist("knowledge_base/test")
print("保存为本地文件成功，开始创建提问引擎")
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
streaming_response =query_engine.query("我们公司项目管理应该使用什么工具?")
print("回答是：")
streaming_response.print_response_stream()

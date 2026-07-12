from dotenv import load_dotenv
import os
import jieba
import numpy as np
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import FAISS, Chroma
from langchain_core.documents import Document

# 优先采用官方接口。openAI接口为服务商为统一标准在官方接口上做的套壳。有些功能可能会不支持
from langchain_community.chat_models import ChatZhipuAI  #测试接入智普ai
from zai import ZhipuAiClient

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
load_dotenv()
key = os.getenv("ZHIPU_KEY")
print(key)
client = ZhipuAiClient(api_key=key)  # 请填写您自己的 API Key

##智普ai的对话模型
# response = client.chat.completions.create(
#     model="glm-4-flash",
#     messages=[
#         {"role": "system", "content": "你是一名资深的心里咨询师"},
#         {"role": "user", "content": "你好，我最近有点不开心"}
#     ],
#     thinking={
#         "type": "enabled"    # 启用深度思考模式
#     },
#     reasoning_effort="max",  # 推理程度
#     max_tokens=65536,          # 最大输出 tokens
#     temperature=1.0           # 控制输出的随机性
# )


##智普ai的向量模型
response = client.embeddings.create(
    model="embedding-2",  # 填写需要调用的模型编码
    input=[
        "美食非常美味，服务员也很友好。",
        "这部电影既刺激又令人兴奋。",
        "阅读书籍是扩展知识的好方法。"
    ],
)
# 获取完整回复
print(response.choices[0].message)

#
# #
# embeddings = ZhipuAIEmbeddings(model="")
# load_dotenv()
# key = os.getenv("ZHIPU_KEY")
# baseUrl = os.getenv("ZHIPU_URL")

#
# # 2 加载PDF
# loader = PyPDFLoader("test.pdf")
# documents = loader.load()
#
#
# # 3 中文优化文本切片
# text_spliter = RecursiveCharacterTextSplitter(
#     chunk_size=500,
#     chunk_overlap=100,
#     separators=["\n\n", "\n", "。", "，", "？", "！", " ", ""]
# )
# split_docs = text_spliter.split_documents(documents)
#
# embeddings =  OpenAIEmbeddings(
#     model="embedding-3",
#     openai_api_key=key,
#     base_url=baseUrl,
#     check_embedding_ctx_length=False
# )
#
# vector_store = Chroma.from_documents(
#     documents=split_docs,
#     embedding=embeddings,
#     persist_directory="./chroma_db1"
# )
#
#
# # 5 检索器
# retriever = vector_store.as_retriever(search_kwargs={"k": 3})
#
#
# # 6 对话模型必须配置方舟地址+密钥
# llm = ChatOpenAI(
#     model="glm-5.2",
#     openai_api_key=key,
#     base_url=baseUrl,
#     temperature=0,
#     timeout=1800
# )
# # 7 提示词
# prompt = ChatPromptTemplate.from_template(
#     """
# 基于下面的文档回答用户问题，只能使用文档里的信息，不要编造
# 如果文档没有相关内容，直接回答：没有找到相关信息
# 文档内容：
# {context}
#
# 用户问题：{input}
# """
# )
#
# # 8 构建RAG链（修正变量拼写）
# combine_docs_chain = create_stuff_documents_chain(llm, prompt)
# retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)
#
#
# # 9 调用（修复双层字典语法错误）
# if __name__ == "__main__":
#     res = retrieval_chain.invoke({"input": "PDF文档里主要讲了什么内容？"})
#     print(res["answer"])
import os

import dotenv
from dotenv import load_dotenv
# 正确导入方式（从langchain主包导入chains模块）
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1 加载环境变量
load_dotenv()
ark_key = os.getenv("ARK_API_KEY")
llm_base_url = os.getenv("LLM_BASE_URL")
llm_ep = os.getenv("LLM_EP_ID")

# 2 加载PDF
loader = PyPDFLoader("test.pdf")
documents = loader.load()

# 3 中文优化文本切片
text_spliter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", "。", "，", "？", "！", " ", ""]
)
split_docs = text_spliter.split_documents(documents)

# 4 多模态向量（doubao-embedding-vision）配置正确
"""
你现在报的 OpenAI 500 InternalServiceError，核心原因：
OpenAIEmbeddings 用 OpenAI 标准 Embedding 请求格式，调用火山方舟多模态向量接口 /embeddings/multimodal，请求体格式不兼容，服务端无法解析直接抛出 500 内部错误。
langchain_openai.OpenAIEmbeddings 只能对接标准纯文本 Embedding 接口，不能直接封装调用火山多模态向量接口；多模态向量需要 [{"type":"text","text":"xxx"}] 格式入参，OpenAIEmbeddings 只会传字符串数组，参数结构不匹配 → 服务端 500。
"""
embedding = OpenAIEmbeddings(
    model="ep-20260624220308-q9kxd",
    openai_api_key=ark_key,
    base_url="https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal",
    check_embedding_ctx_length=False
)

# 向量库持久化
vector_store = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding,
    persist_directory="./chroma_db"
)

# 5 检索器
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# 6 对话模型必须配置方舟地址+密钥
llm = ChatOpenAI(
    model=llm_ep,
    openai_api_key=ark_key,
    base_url=llm_base_url,
    temperature=0,
    timeout=1800
)

# 7 提示词
prompt = ChatPromptTemplate.from_template(
    """
基于下面的文档回答用户问题，只能使用文档里的信息，不要编造
如果文档没有相关内容，直接回答：没有找到相关信息
文档内容：
{context}

用户问题：{input}
"""
)

# 8 构建RAG链（修正变量拼写）
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

# 9 调用（修复双层字典语法错误）
if __name__ == "__main__":
    res = retrieval_chain.invoke({"input": "PDF文档里主要讲了什么内容？"})
    print(res["answer"])
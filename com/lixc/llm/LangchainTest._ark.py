import hashlib
import os
import shutil

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter, Retry
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ArkMultimodalEmbeddings(Embeddings):
    """火山方舟多模态 Embedding，请求体格式符合 /embeddings/multimodal 接口要求"""

    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self._session = requests.Session()
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def _embed_single(self, input_data: dict) -> list[float]:
        """发送单条 embedding 请求，返回一个向量。
        多模态接口会将所有 input 融合为一个向量，因此必须逐条请求。"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": [input_data]}
        resp = self._session.post(self.base_url, json=payload, headers=headers, timeout=60)
        resp.raise_for_status()
        result = resp.json()
        if "data" not in result:
            raise ValueError(f"Embedding 接口返回格式异常: {result}")
        data = result["data"]
        # 多模态接口 data 为单个对象 {"embedding": [...], "object": "embedding"}
        if isinstance(data, dict):
            return data["embedding"]
        if isinstance(data, list) and len(data) > 0:
            return data[0]["embedding"]
        raise ValueError(f"无法解析 embedding 返回: {result}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._embed_single({"type": "text", "text": t}) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single({"type": "text", "text": text})


def main():
    load_dotenv()
    ark_key = os.getenv("ARK_API_KEY")
    llm_base_url = os.getenv("LLM_BASE_URL")
    embedding_ep = os.getenv("LLM_EP_ID")
    chat_model = os.getenv("MODEL_CHAT_ID") or "deepseek-v4-pro-260425"

    # 1 加载 PDF
    try:
        loader = PyPDFLoader("test.pdf")
        documents = loader.load()
    except Exception as e:
        raise RuntimeError(f"PDF 加载失败: {e}") from e

    if not documents:
        raise RuntimeError("PDF 内容为空")

    # 2 中文优化文本切片
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "，", "？", "！", " ", ""]
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"文档切片完成，共 {len(split_docs)} 个片段")

    # 3 多模态向量
    embedding = ArkMultimodalEmbeddings(
        model=embedding_ep,
        api_key=ark_key,
        base_url="https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal",
    )

    # 4 向量库（指纹对比，源文件变化时自动重建）
    persist_dir = "./chroma_db1"
    pdf_path = "test.pdf"
    current_fingerprint = hashlib.md5(open(pdf_path, "rb").read()).hexdigest()
    fingerprint_file = os.path.join(persist_dir, ".fingerprint")

    if os.path.exists(persist_dir):
        stored_fingerprint = ""
        if os.path.exists(fingerprint_file):
            stored_fingerprint = open(fingerprint_file).read().strip()
        if stored_fingerprint == current_fingerprint:
            vector_store = Chroma(
                persist_directory=persist_dir,
                embedding_function=embedding,
            )
            print("向量库指纹匹配，直接加载")
        else:
            shutil.rmtree(persist_dir)
            print("向量库指纹不匹配，重建中...")
    else:
        print("向量库不存在，新建中...")

    need_rebuild = True
    if os.path.exists(persist_dir):
        stored_fingerprint = ""
        if os.path.exists(fingerprint_file):
            stored_fingerprint = open(fingerprint_file).read().strip()
        if stored_fingerprint == current_fingerprint:
            vector_store = Chroma(
                persist_directory=persist_dir,
                embedding_function=embedding,
            )
            need_rebuild = False
            print("向量库指纹匹配，直接加载")
        else:
            shutil.rmtree(persist_dir)
            print("指纹不匹配，重建向量库...")

    if need_rebuild:
        vector_store = Chroma.from_documents(
            documents=split_docs,
            embedding=embedding,
            persist_directory=persist_dir,
        )
        with open(fingerprint_file, "w") as f:
            f.write(current_fingerprint)
        print("向量库构建完成，指纹已保存")

    # 5 检索器（score_threshold 过滤低质量结果）  相似度打分 + 阈值过滤，只保留相似度高于设定值的文档，再最多取前 k 条；
    #score_threshold: 0.3	相似度分数门槛：
    # 只有向量相似度 ≥0.3 的文档才会被纳入候选；
    # 如果所有文档相似度都低于 0.3，返回空列表，不会强行凑够 3 条
    # retriever = vector_store.as_retriever(
    #     search_type="similarity_score_threshold",
    #     search_kwargs={"k": 3, "score_threshold": 0.3}
    # )
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # 6 对话模型
    llm = ChatOpenAI(
        model=chat_model,
        openai_api_key=ark_key,
        base_url=llm_base_url,
        temperature=0,
        timeout=1800
    )

    # 7 提示词
    prompt = ChatPromptTemplate.from_template(
        """
基于下面的文档回答用户问题，只能使用文档里的信息，不要编造。
如果文档没有相关内容，直接回答：没有找到相关信息。

文档内容：
{context}

用户问题：{input}

回答时请在末尾注明信息来源的页码。
"""
    )

    # 8 构建 RAG 链
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

    # 9 调用
    res = retrieval_chain.invoke({"input": "请问这篇文章是讲什么呢？"})
    print(res["answer"])


if __name__ == "__main__":
    main()

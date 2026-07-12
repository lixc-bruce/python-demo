import os

#指定国内镜像源 只有第一次下载的时候配置即可，下载完成之后这段代码可以不用添加到文件中
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 2. 关闭Windows软链接冗余警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from sentence_transformers import SentenceTransformer

#国内阿里魔搭社区直拉
# from modelscope import snapshot_download
# model_dir = snapshot_download("google/embeddinggemma-300m-qat-q4_0-unquantized")

# 指定HuggingFace国内公益镜像源，自动替换下载地址
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# model = SentenceTransformer("unsloth/embeddinggemma-300m-qat-q4_0-unquantized")



model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

query = "Which planet is known as the Red Planet?"
documents = [
    "Venus is often called Earth's twin because of its similar size and proximity.",
    "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
    "Jupiter, the largest planet in our solar system, has a prominent red spot.",
    "Saturn, famous for its rings, is sometimes mistaken for the Red Planet."
]
query_embeddings = model.encode_query(query)
document_embeddings = model.encode_document(documents)
print(query_embeddings.shape, document_embeddings.shape)
# (768,) (4, 768)

# Compute similarities to determine a ranking
similarities = model.similarity(query_embeddings, document_embeddings)
print(similarities)
import os

from langchain_classic.agents import initialize_agent

#必须得加，避免联网检查本地文件是否完整导致的网络超时
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


import numpy as np
from sentence_transformers import SentenceTransformer


def cosine_similarity(text1, text2):
    return np.dot(text1, text2) / (np.linalg.norm(text1) * np.linalg.norm(text2))
texts=[
    "我喜欢编程",
    "写代码是我的爱好",
    "今天天气不错"
]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
query = "Which planet is known as the Red Planet?"
documents = [
    "Venus is often called Earth's twin because of its similar size and proximity.",
    "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
    "Jupiter, the largest planet in our solar system, has a prominent red spot.",
    "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
    "我喜欢编程",
    "写代码是我的爱好",
    "今天天气不错"

]

query_embeddings = model.encode_query(query)
document_embeddings = model.encode_document(documents)
print(query_embeddings.shape, document_embeddings.shape)
# (768,) (4, 768)

# Compute similarities to determine a ranking
similarities = model.similarity(query_embeddings, document_embeddings)
print(similarities)
# embeddings = []
# for text in texts:
#     resp = client.embeddings.create(
#         input=text,
#         model="ep-20260624220308-q9kxd",
#     )
#     embeddings.append(resp.data[0].embedding)
#
#
# for i,t1 in enumerate(texts):
#     for j ,t2 in enumerate(texts):
#         similarity = cosine_similarity(t1, t2)
#         print(f"{t1} vs {t2}: {similarity:.4f}")
agent = initialize_agent()

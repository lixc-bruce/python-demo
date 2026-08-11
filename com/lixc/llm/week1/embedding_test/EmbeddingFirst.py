import os
from pathlib import Path

#设置国内镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 2. 关闭Windows软链接冗余警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
#必须得加，避免联网检查本地文件是否完整导致的网络超时
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# ====== 关键：设置中文字体 ======
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']  # Windows 常用中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

texts = [
    "我喜欢编程", "写代码很有趣", "Python是一门语言",
    "今天天气好", "下雨了", "晴天适合出去玩",
    "苹果很好吃", "香蕉是水果", "我喜欢吃水果",
]
#加载本地模型数据  会有问题 暂时先不使用这种方式
# model_path = Path("~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41").expanduser()
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
## 可选替换：BAAI/bge-small-zh-v1.5 / BAAI/bge-base-zh-v1.5 / BAAI/bge-m3
#model = SentenceTransformer("BAAI/bge-base-zh-v1.5")
embeddings = []

for text in texts:
    embeddings.append(model.encode(text))
#降低到二维可视化
pca = PCA(n_components=2)
reduced_embeddings = pca.fit_transform(np.array(embeddings))

#绘图
plt.figure(figsize=(10, 8))
colors = ['red', 'red', 'red', 'blue', 'blue', 'blue', 'green', 'green', 'green']
for i,text in enumerate(texts):
    plt.scatter(reduced_embeddings[i,0], reduced_embeddings[i,1], c=colors[i])
    plt.annotate(text, xy=(reduced_embeddings[i,0], reduced_embeddings[i,1]))
plt.title("embedding 空间可视化（PCA将维）")
plt.savefig("embedding_viz.png")
print("语义相近的文本在空间中聚集在一起")
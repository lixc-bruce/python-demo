# Day 17（7/21）：Embedding + 向量数据库

> 阶段：第3周 · RAG 检索增强生成
> 主题：选对 Embedding 模型 + pgvector 实战

---

## 今日目标

1. 掌握 Embedding 模型选型
2. 用 Docker 搭建 PostgreSQL + pgvector
3. 实现文档向量存储与相似度检索

---

## 第一部分：Embedding 模型选型

### 主流模型对比

| 模型 | 维度 | 中文支持 | 价格 | 适用场景 |
|------|------|---------|------|---------|
| text-embedding-3-small | 512/1536 | ★★★★ | $0.02/1M | 通用、成本敏感 |
| text-embedding-3-large | 3072 | ★★★★ | $0.13/1M | 高精度需求 |
| bge-large-zh-v1.5 | 1024 | ★★★★★ | 免费（本地） | 中文优先 |
| m3e-base | 768 | ★★★★★ | 免费（本地） | 中文轻量 |
| Jina embeddings v3 | 1024 | ★★★★★ | 有免费额度 | 多语言、长文本 |

### 选型建议

```
中文为主 → bge-large-zh 或 m3e
英文为主 → text-embedding-3-small
中英混合 → text-embedding-3-small（综合好）
本地部署 → bge-large-zh / m3e
成本敏感 → m3e-base（免费且轻量）
```

---

## 第二部分：PostgreSQL + pgvector 搭建

### Docker Compose

```yaml
# docker-compose.yml
version: '3.8'
services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_DB: ragdb
      POSTGRES_USER: raguser
      POSTGRES_PASSWORD: ragpass
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

volumes:
  pgdata:
```

```bash
docker-compose up -d
```

### 建表

```sql
-- 启用向量扩展
CREATE EXTENSION IF NOT EXISTS vector;

-- 文档块表
CREATE TABLE document_chunks (
    id          BIGSERIAL PRIMARY KEY,
    doc_name    VARCHAR(500),
    chunk_index INT,
    content     TEXT,
    embedding   VECTOR(1536)  -- 维度匹配你的 Embedding 模型
);

-- 向量索引（提升检索速度）
CREATE INDEX ON document_chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
```

---

## 第三部分：Spring AI + pgvector 实现

### 配置

```yaml
spring:
  ai:
    openai:
      api-key: ${OPENAI_API_KEY}
    vectorstore:
      pgvector:
        host: localhost
        port: 5432
        database: ragdb
        username: raguser
        password: ragpass
```

### 向量存储 Service

```java
@Service
public class VectorStoreService {

    @Autowired private VectorStore vectorStore;  // Spring AI 自动配置
    @Autowired private EmbeddingModel embeddingModel;

    /**
     * 存储文档块
     */
    public void ingest(String docName, List<String> chunks) {
        List<Document> documents = new ArrayList<>();

        for (int i = 0; i < chunks.size(); i++) {
            Document doc = new Document(
                chunks.get(i),
                Map.of("doc_name", docName, "chunk_index", i)
            );
            documents.add(doc);
        }

        vectorStore.add(documents);  // 自动向量化 + 存储
        System.out.printf("已入库: %s, %d 个块\n", docName, chunks.size());
    }

    /**
     * 相似度检索
     */
    public List<Document> search(String query, int topK) {
        return vectorStore.similaritySearch(
            SearchRequest.defaults()
                .withQuery(query)
                .withTopK(topK)
                .withSimilarityThreshold(0.7)  // 相似度阈值
        );
    }

    /**
     * 带过滤的检索（按文档名过滤）
     */
    public List<Document> searchWithFilter(String query, String docName, int topK) {
        return vectorStore.similaritySearch(
            SearchRequest.defaults()
                .withQuery(query)
                .withTopK(topK)
                .withFilterExpression("doc_name == '" + docName + "'")
        );
    }
}
```

### 数据入库 Runner

```java
@Component
public class DataIngestRunner implements CommandLineRunner {

    @Autowired private DocumentParser parser;
    @Autowired private VectorStoreService vectorStore;

    @Override
    public void run(String... args) {
        // 扫描 knowledge 目录下的所有文档
        Path knowledgeDir = Path.of("knowledge");
        if (!Files.exists(knowledgeDir)) {
            Files.createDirectory(knowledgeDir);
            System.out.println("请将文档放入 knowledge/ 目录");
            return;
        }

        try (var files = Files.list(knowledgeDir)) {
            files.forEach(file -> {
                try {
                    String content = parser.parse(
                        Files.newInputStream(file),
                        file.getFileName().toString()
                    );
                    List<String> chunks = recursiveChunk(content, 500, 100);
                    vectorStore.ingest(file.getFileName().toString(), chunks);
                } catch (Exception e) {
                    System.err.println("入库失败: " + file + " → " + e.getMessage());
                }
            });
        }
    }
}
```

---

## 第四部分：动手验证

### 测试检索效果

```java
@SpringBootTest
class RetrievalTest {

    @Autowired private VectorStoreService vectorStore;

    @Test
    void testRetrieval() {
        String question = "年假申请流程";

        List<Document> results = vectorStore.search(question, 3);

        for (int i = 0; i < results.size(); i++) {
            Document doc = results.get(i);
            System.out.printf("--- 结果 %d (来源: %s, 块 #%s) ---\n",
                i + 1,
                doc.getMetadata().get("doc_name"),
                doc.getMetadata().get("chunk_index"));
            System.out.println(doc.getContent().substring(0,
                Math.min(200, doc.getContent().length())));
            System.out.println();
        }
    }
}
```

---

## 今日检查清单

- [ ] 能根据场景选择合适的 Embedding 模型
- [ ] pgvector 环境搭建成功（Docker）
- [ ] 实现了文档 → 切块 → 向量化 → 入库 的完整流程
- [ ] 检索接口能返回 Top-K 相关文档块
- [ ] 验证了检索结果的语义相关性

---

## 明天预告（Day 18）

**Spring AI RAG 完整实现**：端到端的文档问答系统

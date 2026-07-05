# Day 41（8/14）：Docker 部署 + README

> 阶段：第6周 · 综合实战项目
> 主题：容器化部署 + 项目文档

---

## 今日目标

1. Docker Compose 一键部署全套服务
2. 撰写项目 README
3. 提交到 GitHub

---

## 第一部分：Docker 化

### Spring Boot Dockerfile

```dockerfile
# Dockerfile
FROM eclipse-temurin:21-jre-alpine

WORKDIR /app
COPY target/*.jar app.jar

EXPOSE 8080
ENTRYPOINT ["java", "-jar", "app.jar"]
```

### docker-compose.yml

```yaml
version: '3.8'
services:
  # PostgreSQL + pgvector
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
      - ./init.sql:/docker-entrypoint-initdb.d/init.sql
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "raguser"]
      interval: 10s
      retries: 5

  # Spring Boot 后端
  backend:
    build: .
    ports:
      - "8080:8080"
    environment:
      SPRING_DATASOURCE_URL: jdbc:postgresql://postgres:5432/ragdb
      SPRING_DATASOURCE_USERNAME: raguser
      SPRING_DATASOURCE_PASSWORD: ragpass
      OPENAI_API_KEY: ${OPENAI_API_KEY}
    depends_on:
      postgres:
        condition: service_healthy

  # Vue 前端 (Nginx)
  frontend:
    build: ./frontend
    ports:
      - "80:80"
    depends_on:
      - backend

volumes:
  pgdata:
```

### 前端 Nginx 配置

```nginx
server {
    listen 80;

    location / {
        root /usr/share/nginx/html;
        try_files $uri /index.html;
    }

    location /api/ {
        proxy_pass http://backend:8080/api/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### 初始化 SQL

```sql
-- init.sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    filename    VARCHAR(500),
    file_type   VARCHAR(50),
    file_size   BIGINT,
    uploaded_by VARCHAR(100),
    department  VARCHAR(100),
    created_at  TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS conversations (
    id          BIGSERIAL PRIMARY KEY,
    user_id     VARCHAR(100),
    question    TEXT,
    answer      TEXT,
    sources     JSONB,
    feedback    VARCHAR(20),
    created_at  TIMESTAMP DEFAULT NOW()
);
```

### 启动

```bash
# 一键启动
docker-compose up -d

# 查看日志
docker-compose logs -f backend

# 验证
curl http://localhost:8080/api/documents
curl http://localhost:8080/api/qa/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"年假有几天？","department":"HR","userId":"test"}'
```

---

## 第二部分：项目 README

```markdown
# 企业知识库助手 (Enterprise Knowledge Base Assistant)

基于 RAG（检索增强生成）的企业内部文档智能问答系统。

## 功能

- 📄 **文档管理**：上传 PDF/Word/Markdown，自动解析入库
- 🤖 **智能问答**：自然语言提问，基于知识库精准回答
- 📎 **来源引用**：每条回答标注信息来源，可追溯
- 💬 **多轮对话**：上下文记忆，支持连续追问
- 🔐 **权限隔离**：按部门限制文档检索范围
- 👍 **反馈闭环**：点赞/踩，持续优化

## 技术栈

| 层级 | 技术 |
|------|------|
| 后端 | Spring Boot 3 + Spring AI |
| 向量存储 | PostgreSQL + pgvector |
| 文档解析 | Apache Tika |
| LLM | OpenAI GPT-4o / DeepSeek |
| 前端 | Vue3 + Element Plus |
| 部署 | Docker Compose |

## 快速开始

### 环境要求
- JDK 21
- Docker & Docker Compose
- OpenAI API Key

### 启动

\`\`\`bash
# 1. 克隆项目
git clone https://github.com/xxx/knowledge-base-assistant.git
cd knowledge-base-assistant

# 2. 启动服务
export OPENAI_API_KEY=sk-xxx
docker-compose up -d

# 3. 访问
# 前端: http://localhost
# API文档: http://localhost:8080/swagger-ui.html
\`\`\`

### 使用

\`\`\`bash
# 上传文档
curl -X POST http://localhost:8080/api/documents/upload \
  -F "file=@employee-handbook.pdf" \
  -F "department=HR"

# 提问
curl -X POST http://localhost:8080/api/qa/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"年假有几天？","department":"HR","userId":"user1"}'
\`\`\`

## 项目结构

\`\`\`
├── src/main/java/com/example/rag/
│   ├── controller/     # API 控制器
│   ├── service/        # 业务逻辑
│   ├── parser/         # 文档解析
│   ├── chunker/        # 文本切块
│   └── config/         # 配置
├── frontend/           # Vue3 前端
├── knowledge/          # 知识库文档
├── docker-compose.yml
├── Dockerfile
└── README.md
\`\`\`

## License

MIT
```

---

## 第三部分：提交到 GitHub

```bash
git init
git add .
git commit -m "feat: 企业知识库助手 - RAG智能问答系统"

# .gitignore
cat > .gitignore << 'EOF'
target/
node_modules/
.knowledge/
*.env
.env
EOF

git remote add origin https://github.com/xxx/knowledge-base-assistant.git
git push -u origin main
```

---

## 今日检查清单

- [ ] docker-compose up 一键启动成功
- [ ] 前端可访问（http://localhost）
- [ ] API 可访问（http://localhost:8080）
- [ ] 上传文档 → 提问 → 获取答案 → 来源引用 全流程通
- [ ] README 撰写完整
- [ ] 代码提交到 GitHub

---

## 明天预告（Day 42 · 总总结）

**6 周学习总结**：回顾全部学习历程，展示最终成果

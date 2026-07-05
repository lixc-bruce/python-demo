# Day 26（7/30）：动手实战 —— 数据库问答 Agent

> 阶段：第4周 · Agent + Function Calling
> 主题：用户说人话 → SQL → 执行 → 解读结果

---

## 今日目标

1. 实现 NL2SQL Agent（自然语言 → SQL）
2. 安全执行 SQL 并解读结果
3. 支持多表关联查询

---

## 第一部分：工具定义

```java
@Component
public class DatabaseTools {

    @Autowired private JdbcTemplate jdbc;

    /**
     * 核心工具：执行只读 SQL 查询
     * 安全考虑：仅允许 SELECT，拒绝 INSERT/UPDATE/DELETE/DROP
     */
    @Tool(name = "execute_sql",
          description = """
            执行只读SQL查询。支持SELECT语句。
            表结构：
            - customers(id, name, phone, level, created_at)
            - orders(id, customer_id, product, amount, status, created_at)
            - products(id, name, category, price, stock)
            """)
    public String executeSql(
            @ToolParam(description = "只读SQL查询语句，仅支持SELECT") String sql) {

        // 安全检查
        String upperSql = sql.trim().toUpperCase();
        if (!upperSql.startsWith("SELECT")) {
            return "错误：仅允许 SELECT 查询。收到: " + sql;
        }
        String[] forbidden = {"INSERT", "UPDATE", "DELETE", "DROP",
                              "ALTER", "TRUNCATE", "CREATE"};
        for (String word : forbidden) {
            if (upperSql.contains(word)) {
                return "错误：SQL 包含禁止的关键字: " + word;
            }
        }

        try {
            List<Map<String, Object>> rows = jdbc.queryForList(sql);

            if (rows.isEmpty()) {
                return "查询结果为空";
            }

            // 格式化输出
            StringBuilder sb = new StringBuilder();
            sb.append("查询结果 (").append(rows.size()).append("行):\n");

            // 表头
            if (!rows.isEmpty()) {
                sb.append(String.join(" | ", rows.get(0).keySet())).append("\n");
                sb.append("-".repeat(50)).append("\n");
            }

            // 数据行（最多 20 行）
            for (int i = 0; i < Math.min(rows.size(), 20); i++) {
                sb.append(rows.get(i).values().stream()
                    .map(v -> v == null ? "NULL" : v.toString())
                    .collect(Collectors.joining(" | ")));
                sb.append("\n");
            }

            if (rows.size() > 20) {
                sb.append("...(共 ").append(rows.size()).append(" 行，仅显示前20)");
            }

            return sb.toString();
        } catch (Exception e) {
            return "SQL 执行错误: " + e.getMessage() + "\n请修正 SQL 后重试。";
        }
    }

    /**
     * 获取表结构信息
     */
    @Tool(name = "describe_table",
          description = "获取指定表的结构信息（列名、类型）")
    public String describeTable(
            @ToolParam(description = "表名: customers/orders/products") String tableName) {

        // 白名单校验
        Set<String> allowed = Set.of("customers", "orders", "products");
        if (!allowed.contains(tableName)) {
            return "表不存在: " + tableName + "。可用的表: " + allowed;
        }

        return switch (tableName) {
            case "customers" -> """
                表: customers
                列:
                - id (VARCHAR): 客户ID, 如 CUS-001
                - name (VARCHAR): 客户姓名
                - phone (VARCHAR): 手机号
                - level (VARCHAR): 会员等级: normal/silver/gold/vip
                - created_at (TIMESTAMP): 注册时间
                """;
            case "orders" -> """
                表: orders
                列:
                - id (VARCHAR): 订单ID, 如 ORD-001
                - customer_id (VARCHAR): 客户ID, 关联 customers.id
                - product (VARCHAR): 商品名称
                - amount (DECIMAL): 订单金额
                - status (VARCHAR): 状态: pending/shipped/completed/cancelled
                - created_at (TIMESTAMP): 下单时间
                """;
            case "products" -> """
                表: products
                列:
                - id (VARCHAR): 商品ID
                - name (VARCHAR): 商品名称
                - category (VARCHAR): 品类
                - price (DECIMAL): 单价
                - stock (INT): 库存数量
                """;
            default -> "未知表";
        };
    }
}
```

---

## 第二部分：Agent Service

```java
@Service
public class DatabaseAgentService {

    @Autowired private ChatClient.Builder builder;
    @Autowired private DatabaseTools dbTools;

    public String ask(String question) {
        return builder.build().prompt()
            .system("""
                你是数据分析助手。用户用自然语言提问，你生成SQL查询数据库，
                然后解读查询结果给用户。

                规则：
                1. 不确定的表结构先用 describe_table 查看
                2. SQL查询用 execute_sql 执行
                3. 结果为空时，如实告知用户
                4. 将查询结果翻译为用户能理解的自然语言
                """)
            .user(question)
            .tools(dbTools)
            .call()
            .content();
    }
}
```

---

## 第三部分：交互示例

```
用户："哪个会员等级的客户最多？"

Agent:
  1. describe_table("customers") → 了解表结构
  2. execute_sql("SELECT level, COUNT(*) cnt FROM customers GROUP BY level ORDER BY cnt DESC")
  → 结果:
    normal | 452
    silver | 128
    gold   | 45
    vip    | 12
  3. 解读: "各会员等级客户数量如下：普通会员最多(452人)，其次银卡(128人)、金卡(45人)、VIP(12人)。"
```

```
用户："上个月销售额最高的3个商品是什么？"

Agent:
  1. describe_table("orders") → 了解 orders 表
  2. execute_sql("
    SELECT product, SUM(amount) total
    FROM orders
    WHERE created_at >= '2026-06-01' AND created_at < '2026-07-01'
      AND status != 'cancelled'
    GROUP BY product
    ORDER BY total DESC
    LIMIT 3
  ")
  → 解读结果
```

---

## 第四部分：安全注意事项

```java
// SQL 注入防护 —— 永远不要拼接用户输入！
// 让模型生成完整的参数化 SQL，由数据库驱动处理

// 权限最小化 —— 数据库账号只授予 SELECT 权限
// CREATE USER 'agent_readonly'@'%' IDENTIFIED BY 'xxx';
// GRANT SELECT ON mydb.* TO 'agent_readonly'@'%';

// 查询限流
@Tool(name = "execute_sql", description = "...")
public String executeSql(@ToolParam String sql) {
    // 限制返回行数
    if (!sql.toUpperCase().contains("LIMIT")) {
        sql += " LIMIT 100";  // 强制添加
    }

    // 限制执行时间
    try {
        jdbc.setQueryTimeout(10);  // 10秒超时
        return jdbc.queryForList(sql).toString();
    } catch (QueryTimeoutException e) {
        return "查询超时，请优化SQL或缩小查询范围";
    }
}
```

---

## 今日检查清单

- [ ] 用 @Tool 定义了 execute_sql 和 describe_table
- [ ] SQL 安全检查生效（拒绝非 SELECT）
- [ ] Agent 能自动查看表结构 → 生成 SQL → 执行 → 解读
- [ ] 处理了查询为空的情况
- [ ] 数据库账号仅授予 SELECT 权限

---

## 明天预告（Day 27）

**动手：会议安排 Agent**——查日历 → 找人空闲 → 预订会议室 → 发邮件

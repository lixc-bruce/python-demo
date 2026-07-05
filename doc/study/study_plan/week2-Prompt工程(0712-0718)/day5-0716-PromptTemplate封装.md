# Day 12（7/16）：PromptTemplate 模板引擎封装

> 阶段：第2周 · Prompt Engineering 深入
> 主题：构建可复用的 Prompt 模板系统

---

## 今日目标

1. 封装支持变量注入的 PromptTemplate 引擎
2. 实现模板继承和组合
3. 支持 Few-shot 示例的动态管理

---

## 第一部分：PromptTemplate 核心设计

### 需求分析

```
一个可用的 Prompt 模板引擎需要：
1. 变量注入：Hello {name}, today is {date}
2. 条件渲染：IF 有历史记录 THEN 渲染历史区块
3. Few-shot 管理：动态增删示例
4. 模板继承：基础模板 → 子模板覆盖特定区块
```

### Java 实现

```java
@Component
public class PromptTemplate {

    private final String template;
    private final Map<String, Object> variables = new HashMap<>();
    private final List<Example> examples = new ArrayList<>();

    public PromptTemplate(String template) {
        this.template = template;
    }

    // Fluent API
    public PromptTemplate set(String key, Object value) {
        variables.put(key, value);
        return this;
    }

    public PromptTemplate addExample(String input, String output) {
        examples.add(new Example(input, output));
        return this;
    }

    public String render() {
        String result = template;

        // 1. 替换变量
        for (var entry : variables.entrySet()) {
            result = result.replace("{" + entry.getKey() + "}",
                                     String.valueOf(entry.getValue()));
        }

        // 2. 渲染 Few-shot 示例
        if (!examples.isEmpty()) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < examples.size(); i++) {
                Example e = examples.get(i);
                sb.append("示例 ").append(i + 1).append("：\n");
                sb.append("输入：").append(e.input).append("\n");
                sb.append("输出：").append(e.output).append("\n\n");
            }
            result = result.replace("{examples}", sb.toString());
        } else {
            result = result.replace("{examples}", "");
        }

        return result;
    }

    record Example(String input, String output) {}
}
```

### 使用示例

```java
// 定义模板
String sqlTemplate = """
    你是 SQL 专家。将自然语言翻译为 SQL。

    {examples}
    现在翻译：
    输入：{input}
    输出：""";

// 使用
String prompt = new PromptTemplate(sqlTemplate)
    .addExample("查询所有年龄大于18的用户",
                "SELECT * FROM users WHERE age > 18")
    .addExample("统计各部门平均薪资",
                "SELECT dept, AVG(salary) FROM employees GROUP BY dept")
    .set("input", "找出销售额最高的3个产品")
    .render();

// 调用模型
String sql = llmClient.chat("openai", prompt);
```

---

## 第二部分：模板文件管理

### 把 Prompt 模板存到 classpath 文件

```
resources/
└── prompts/
    ├── sql-translator.txt
    ├── code-reviewer.txt
    ├── sentiment-analyzer.txt
    └── api-doc-generator.txt
```

### 模板加载器

```java
@Component
public class PromptLoader {

    private final Map<String, String> templates = new HashMap<>();

    @PostConstruct
    public void load() throws IOException {
        Resource[] resources = new PathMatchingResourcePatternResolver()
            .getResources("classpath:prompts/*.txt");

        for (Resource res : resources) {
            String name = res.getFilename().replace(".txt", "");
            String content = new String(res.getInputStream().readAllBytes(), UTF_8);
            templates.put(name, content);
        }
    }

    public PromptTemplate load(String name) {
        String template = templates.get(name);
        if (template == null) {
            throw new IllegalArgumentException("Template not found: " + name);
        }
        return new PromptTemplate(template);
    }
}

// 使用
String prompt = promptLoader.load("sql-translator")
    .addExample("...", "...")
    .set("input", "查询所有用户")
    .render();
```

---

## 第三部分：模板函数

```java
// 支持模板内调用函数
public class PromptTemplate {

    // 内置函数
    private static final Pattern FUNC_PATTERN =
        Pattern.compile("\\{(\\w+)\\((.*?)\\)\\}");

    public String render() {
        String result = template;

        // 处理函数调用：{format_date(timestamp)}
        Matcher matcher = FUNC_PATTERN.matcher(result);
        StringBuffer sb = new StringBuffer();
        while (matcher.find()) {
            String funcName = matcher.group(1);
            String arg = matcher.group(2);
            String value = executeFunction(funcName, arg);
            matcher.appendReplacement(sb, value);
        }
        matcher.appendTail(sb);

        // 处理变量替换
        result = sb.toString();
        for (var entry : variables.entrySet()) {
            result = result.replace("{" + entry.getKey() + "}",
                                     String.valueOf(entry.getValue()));
        }

        return result;
    }

    private String executeFunction(String funcName, String arg) {
        return switch (funcName) {
            case "now"       -> LocalDateTime.now().toString();
            case "uppercase" -> arg.toUpperCase();
            case "lowercase" -> arg.toLowerCase();
            case "length"    -> String.valueOf(arg.length());
            default -> "{unknown:" + funcName + "}";
        };
    }
}

// 模板中使用
// "当前时间：{now()}，请将以下内容转大写：{uppercase({input})}"
```

---

## 动手任务

1. 封装 PromptTemplate 工具类，支持变量、示例、函数
2. 抽取 3 个工作中的 Prompt 存为模板文件
3. 写单测验证模板渲染结果

---

## 今日检查清单

- [ ] 封装了 PromptTemplate（变量 + Few-shot + 函数）
- [ ] Prompt 模板文件化管理
- [ ] 模板支持 Fluent API 链式调用
- [ ] 写单测验证模板渲染正确性

---

## 明天预告（Day 13）

**Few-shot 模板管理 + 自动评估**：动态示例选择 + 用模型评估模型输出质量

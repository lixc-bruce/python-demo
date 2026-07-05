# Day 24（7/28）：Spring AI Function Calling 实现

> 阶段：第4周 · Agent + Function Calling
> 主题：Java 侧完整 Agent 实现

---

## 今日目标

1. 掌握 @Tool 注解定义工具方法
2. 实现完整的 Agent 循环
3. 让 Agent 自主决策调用哪些工具

---

## 第一部分：@Tool 注解定义工具

```java
@Component
public class CustomerServiceTools {

    @Autowired private CustomerRepository customerRepo;
    @Autowired private OrderRepository orderRepo;

    /**
     * @Tool 注解让 Spring AI 自动将方法注册为 Function Calling 工具
     * description 就是模型的"使用说明书"
     */
    @Tool(name = "search_customer",
          description = "按姓名或手机号搜索客户。返回客户ID、姓名、手机号、会员等级")
    public String searchCustomer(
            @ToolParam(description = "客户姓名或手机号") String keyword,
            @ToolParam(description = "搜索类型: name 或 phone") String searchType) {

        Customer customer = "name".equals(searchType)
            ? customerRepo.findByName(keyword)
            : customerRepo.findByPhone(keyword);

        if (customer == null) {
            return "未找到客户: " + keyword;
        }
        return String.format("客户ID: %s, 姓名: %s, 会员等级: %s, 注册时间: %s",
            customer.getId(), customer.getName(),
            customer.getLevel(), customer.getCreatedAt());
    }

    @Tool(name = "query_orders",
          description = "查询客户的订单列表。返回订单ID、商品、金额、状态、运单号")
    public String queryOrders(
            @ToolParam(description = "客户ID，如 CUS-12345") String customerId,
            @ToolParam(description = "订单状态过滤: all/pending/shipped/completed")
            String status) {

        List<Order> orders = "all".equals(status)
            ? orderRepo.findByCustomerId(customerId)
            : orderRepo.findByCustomerIdAndStatus(customerId, status);

        if (orders.isEmpty()) {
            return "客户 " + customerId + " 暂无" +
                   ("all".equals(status) ? "" : status + "状态") + "订单";
        }

        return orders.stream()
            .map(o -> String.format("订单#%s: %s, ¥%s, 状态:%s",
                o.getId(), o.getProduct(), o.getAmount(), o.getStatus()))
            .collect(Collectors.joining("\n"));
    }

    @Tool(name = "track_logistics",
          description = "根据运单号查询物流信息。返回当前位置和预计送达时间")
    public String trackLogistics(
            @ToolParam(description = "快递运单号") String trackingNumber) {
        LogisticsInfo info = logisticsService.track(trackingNumber);
        if (info == null) {
            return "运单 " + trackingNumber + " 暂无物流信息";
        }
        return String.format("运单%s: %s, 当前位置:%s, 预计:%s",
            trackingNumber, info.getStatus(),
            info.getLocation(), info.getEstimatedDelivery());
    }
}
```

---

## 第二部分：Agent Service

```java
@Service
public class AgentService {

    @Autowired private ChatClient.Builder builder;
    @Autowired private CustomerServiceTools tools;

    /**
     * Agent 主循环
     */
    public String execute(String task) {
        List<Message> messages = new ArrayList<>();
        messages.add(new UserMessage(task));

        for (int step = 0; step < 10; step++) {
            var response = builder.build().prompt()
                .messages(messages)
                .tools(tools)  // 注入工具
                .call()
                .chatResponse();

            Message msg = response.getResult().getOutput();

            // 判断是否有工具调用
            if (hasToolCalls(msg)) {
                // 执行工具调用
                List<Message> toolResults = executeToolCalls(msg);
                messages.add(msg);          // assistant 的 tool_calls 消息
                messages.addAll(toolResults); // tool 的返回消息
            } else {
                // 没有工具调用 = 最终回答
                return msg.getContent();
            }
        }

        return "抱歉，任务太复杂，请简化后重试。";
    }

    private boolean hasToolCalls(Message msg) {
        return msg instanceof AssistantMessage am
            && am.getToolCalls() != null
            && !am.getToolCalls().isEmpty();
    }

    private List<Message> executeToolCalls(Message msg) {
        AssistantMessage am = (AssistantMessage) msg;
        List<Message> results = new ArrayList<>();

        for (ToolCall tc : am.getToolCalls()) {
            try {
                // 反射调用 @Tool 方法
                String result = ToolCallExecutor.execute(tc, tools);
                results.add(new ToolResponseMessage(tc.getId(), result));
            } catch (Exception e) {
                results.add(new ToolResponseMessage(tc.getId(),
                    "工具调用失败: " + e.getMessage()));
            }
        }
        return results;
    }
}
```

---

## 第三部分：Agent Controller

```java
@RestController
@RequestMapping("/api/agent")
public class AgentController {

    @Autowired private AgentService agentService;

    @PostMapping("/execute")
    public Map<String, Object> execute(@RequestBody String task) {
        long start = System.currentTimeMillis();
        String answer = agentService.execute(task);
        long time = System.currentTimeMillis() - start;

        return Map.of(
            "task", task,
            "answer", answer,
            "elapsed_ms", time
        );
    }

    @PostMapping(value = "/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<String> executeStream(@RequestBody String task) {
        // 流式 Agent（能看到模型思考过程）
        return agentService.executeStream(task);
    }
}
```

---

## 第四部分：Agent 执行日志

为了 Debug Agent 行为，必须记录每一步：

```java
@Component
public class AgentLogger {

    private static final Logger log = LoggerFactory.getLogger("AGENT");

    public void logStep(int step, String action, String detail) {
        log.info("[Step {}] {}: {}", step, action, detail);
    }

    public void logToolCall(String toolName, String args, String result) {
        log.info("  🔧 {} ({}) → {}", toolName, args,
            result.length() > 100 ? result.substring(0, 100) + "..." : result);
    }

    public void logFinalAnswer(String answer) {
        log.info("  ✅ 最终回答: {}", answer.length() > 200 ?
            answer.substring(0, 200) + "..." : answer);
    }
}
```

### 日志示例

```
[Step 1] 模型决定调用工具
  🔧 search_customer ({"keyword":"张三","searchType":"name"})
     → 客户ID: CUS-123, 姓名: 张三, 会员等级: VIP
[Step 2] 模型决定再次调用工具
  🔧 query_orders ({"customerId":"CUS-123","status":"all"})
     → 订单#001: iPhone 15, ¥8999, 状态:shipped, 运单:SF123
[Step 3] 模型决定调用物流查询
  🔧 track_logistics ({"tracking_number":"SF123"})
     → 运单SF123: 派送中, 当前位置:北京分拣中心, 预计:今天18:00前
[Step 4] 模型生成最终回答
  ✅ 最终回答: 您好张三，您的订单#001（iPhone 15）正在派送中...
```

---

## 今日检查清单

- [ ] 用 @Tool 注解定义了至少 3 个工具方法
- [ ] tool 的 description 清楚描述了功能和适用场景
- [ ] Agent 能自动判断是否需要调用工具
- [ ] Agent 能自动选择正确的工具和参数
- [ ] 多步工具调用能正确串联
- [ ] Agent 日志能清晰展示每一步推理过程

---

## 明天预告（Day 25）

**Agent 循环深入**：错误恢复、超时处理、上下文压缩

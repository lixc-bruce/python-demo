# Day 27（7/31）：动手实战 —— 会议安排 Agent

> 阶段：第4周 · Agent + Function Calling
> 主题：多工具串联 —— 日历 + 会议室 + 邮件

---

## 今日目标

1. 实现多工具协作的 Agent
2. 理解 Agent 在复杂业务流程中的应用
3. 掌握工具之间的数据传递模式

---

## 第一部分：工具定义

```java
@Component
public class MeetingTools {

    @Tool(name = "check_calendar",
          description = "查询指定人员在指定时间段的日历忙闲状态")
    public String checkCalendar(
            @ToolParam(description = "人员姓名") String person,
            @ToolParam(description = "日期，格式 YYYY-MM-DD") String date,
            @ToolParam(description = "开始时间，格式 HH:MM") String startTime,
            @ToolParam(description = "结束时间，格式 HH:MM") String endTime) {

        // 模拟日历查询
        List<CalendarEvent> events = calendarService.getEvents(person, date);
        boolean conflict = events.stream()
            .anyMatch(e -> e.overlaps(startTime, endTime));

        if (conflict) {
            return String.format("%s 在 %s %s-%s 已有安排:\n%s",
                person, date, startTime, endTime,
                events.stream().map(CalendarEvent::toString)
                    .collect(Collectors.joining("\n")));
        }
        return String.format("%s 在 %s %s-%s 空闲", person, date, startTime, endTime);
    }

    @Tool(name = "find_available_room",
          description = "查找指定时间段可用的会议室")
    public String findAvailableRoom(
            @ToolParam(description = "日期 YYYY-MM-DD") String date,
            @ToolParam(description = "开始时间 HH:MM") String startTime,
            @ToolParam(description = "结束时间 HH:MM") String endTime,
            @ToolParam(description = "所需容量（人数）") int capacity) {

        List<Room> rooms = roomService.findAvailable(date, startTime, endTime, capacity);

        if (rooms.isEmpty()) {
            return String.format("%s %s-%s 没有可用的会议室（需求: %d人）",
                date, startTime, endTime, capacity);
        }

        return "可用会议室:\n" + rooms.stream()
            .map(r -> String.format("- %s (%d人, %s层, 设备:%s)",
                r.getName(), r.getCapacity(), r.getFloor(), r.getEquipment()))
            .collect(Collectors.joining("\n"));
    }

    @Tool(name = "book_meeting",
          description = "预订会议室并发送邀请邮件")
    public String bookMeeting(
            @ToolParam(description = "日期 YYYY-MM-DD") String date,
            @ToolParam(description = "开始时间 HH:MM") String startTime,
            @ToolParam(description = "结束时间 HH:MM") String endTime,
            @ToolParam(description = "会议室名称") String roomName,
            @ToolParam(description = "会议主题") String subject,
            @ToolParam(description = "参会人员，逗号分隔") String attendees) {

        // 1. 预订会议室
        boolean booked = roomService.book(roomName, date, startTime, endTime);
        if (!booked) {
            return "预订失败：" + roomName + " 在此时段已被预订";
        }

        // 2. 发送邀请
        List<String> emailList = Arrays.asList(attendees.split(","));
        emailService.sendInvitation(emailList, subject, date, startTime, endTime, roomName);

        return String.format("""
            会议预订成功！
            主题: %s
            时间: %s %s-%s
            地点: %s
            参会人: %s
            邀请邮件已发送""",
            subject, date, startTime, endTime, roomName, attendees);
    }

    @Tool(name = "check_dietary_restrictions",
          description = "查询参会人员的饮食限制（如果会议涉及餐饮）")
    public String checkDietary(@ToolParam(description = "人员列表，逗号分隔") String attendees) {
        List<String> people = Arrays.asList(attendees.split(","));
        Map<String, String> restrictions = userService.getDietaryRestrictions(people);

        if (restrictions.isEmpty()) {
            return "无特殊饮食要求";
        }

        return restrictions.entrySet().stream()
            .map(e -> e.getKey() + ": " + e.getValue())
            .collect(Collectors.joining("\n"));
    }
}
```

---

## 第二部分：Agent Prompt 设计

```java
@Service
public class MeetingAgentService {

    @Autowired private ChatClient.Builder builder;
    @Autowired private MeetingTools tools;

    private static final String SYSTEM_PROMPT = """
        你是智能会议安排助手。帮助用户高效安排会议。

        工作流程：
        1. 确认会议主题、时间、参会人员
        2. 检查所有参会人员的日历（逐一检查）
        3. 如果有人时间冲突，建议备选时间
        4. 查找合适的会议室（根据人数）
        5. 确认后预订会议室并发送邀请

        规则：
        - 每次安排前必须先检查日历
        - 会议室容量必须 >= 参会人数
        - 预订前跟用户确认关键信息
        - 遇到冲突主动建议替代方案
        """;

    public String arrangeMeeting(String request) {
        return builder.build().prompt()
            .system(SYSTEM_PROMPT)
            .user(request)
            .tools(tools)
            .call()
            .content();
    }
}
```

---

## 第三部分：交互示例

```
用户："帮我安排下周三下午2点到4点的项目评审会，参会人：
      张三、李四、王五、赵六，大概10个人"

Agent 内部过程:
  Step 1: check_calendar("张三", "2026-07-15", "14:00", "16:00")
          → 空闲
  Step 2: check_calendar("李四", "2026-07-15", "14:00", "16:00")
          → 空闲
  Step 3: check_calendar("王五", "2026-07-15", "14:00", "16:00")
          → 冲突！已有一个周会 14:00-15:30
  Step 4: (检测到冲突) "王五在14:00-15:30已有周会，
          建议调整为15:30-17:30，或者改为周四同一时间。您觉得呢？"

用户: "那就调到15:30吧"

Agent:
  Step 5: check_calendar("王五", "2026-07-15", "15:30", "17:30")
          → 空闲
  Step 6: check_calendar("赵六", "2026-07-15", "15:30", "17:30")
          → 空闲
  Step 7: find_available_room("2026-07-15", "15:30", "17:30", 10)
          → 会议室A(12人) / 会议室B(20人)
  Step 8: book_meeting("2026-07-15", "15:30", "17:30", "会议室A",
                        "项目评审会", "张三,李四,王五,赵六")
          → 预订成功

最终回答:
  "已为您安排：项目评审会
   📅 7月15日（周三）15:30-17:30
   🏢 会议室A（12人，3层）
   👥 张三、李四、王五、赵六
   📧 邀请邮件已发送
   ⚠️ 注意：王五原14:00-15:30有会，已在15:30后安排"
```

---

## 第四部分：Agent 设计模式总结

| 模式 | 说明 | 本次使用 |
|------|------|---------|
| **工具链** | 一个工具的输出 = 下一个工具的输入 | check → find → book |
| **确认点** | 关键操作前向用户确认 | 预订前确认时间/会议室 |
| **冲突处理** | 检测问题 → 建议替代方案 | 日历冲突 → 推荐时间 |
| **降级优雅** | 部分失败不崩溃 | 一人日历查不到，跳过继续 |

---

## 今日检查清单

- [ ] 实现了至少 3 个相互协作的工具
- [ ] Agent 能检查日历冲突并提出替代方案
- [ ] 预订前有确认步骤
- [ ] 工具之间的数据正确传递

---

## 明天预告（Day 28 · 周总结）

**第4周总结**：Agent 知识体系回顾 + Agent 框架对比（LangChain4j vs Spring AI）

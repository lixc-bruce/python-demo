"""
1.langchain  接口调用，跟大模型接口调用有什么区别？ 为什么需要langchain。提示词模板，响应解析器   得到链
2. 把demo部署成服务 调用langchain的server组件
3.langsmith的作用，以及apiKey的注册
4.聊天机器人 保存聊天的历史记录 langchain_community  ChatMessageHistory
5.将本地文档向量化到向量数据库，并将用户的请求从向量数据库中检索，搜索对应的上下文，发送给llm
    5.1 思考：既然已经搜索到答案了为什么还要发送给大模型呢？我看最终的输出跟文档的内容是完全一样的呢？
6.什么时候回用到分词器？ jieba分词器
"""
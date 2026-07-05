#文档字符串，第一行应为对象用途的简短摘要。
#当文档有多行时，第二行应为空白行，后面的行可以包含若干的段落，描述对象的调用约定、副作用等
def my_function():
    """
    do nothing here but document it
No, really, it doesn't do anything:

        >>> my_function()
        >>>
    """
    pass
print(my_function.__doc__)
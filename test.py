
#python 标识符
# 在 Python 里，标识符由字母、数字、下划线组成。
# 在 Python 中，所有标识符可以包括英文、数字以及下划线(_)，但不能以数字开头。
# Python 中的标识符是区分大小写的。
# 以下划线开头的标识符是有特殊意义的。以单下划线开头 _foo 的代表不能直接访问的类属性，需通过类提供的接口进行访问，不能用 from xxx import * 而导入。
# 以双下划线开头的 __foo 代表类的私有成员，以双下划线开头和结尾的 __foo__ 代表 Python 里特殊方法专用的标识，如 __init__() 代表类的构造函数。
# Python 可以同一行显示多条语句，方法是用分号 ; 分开，如：print ('hello');print ('runoob');
print("hello world")
print("你好，世界")
# 使用缩进来标识代码块
# IndentationError: unindent does not match any outer indentation level错误表明，你使用的缩进方式不一致
if True:
    print("Answer")
    print("True")
else:
    print("Answer")
    print("False")
#多行语句 python中一般以新行作为语句的结束符，但是我们可以使用斜杠\来将一行的语句分为多行显示
#语句中包含[]{}()的不需要使用多行连接符
item_one = 1
item_two = 2
item_three = 3
total = item_one + \
    item_two + \
    item_three
print(total)


days=["Monday","Tuesday",
      "Wednesday","Thursday",
      "Friday","Saturday","Sunday"]
print(days)


word = "word"
sentence = "这是一个句子"
paragraph ='''这是一个段落，
包含了很多的单词和句子'''
print(word)
print(sentence)
print(paragraph)
'''
这是一个多行注释,使用单引号
这是一个多行注释,使用单引号
'''

"""
这是一个多行注释，使用双引号
这是一个多行注释，使用双引号
这是一个多行注释，使用双引号
"""
#print 输出默认是换行的，如果想要实现不换行，需要在变量的末尾加上,
x="a"
y="b"
print(x)
print(y)
print('------------------')
print(x),print(y)
print('------------------')
print(x,y)



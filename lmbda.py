def make_increment():
    return lambda x: x+1
f = make_increment()  #先将42赋值给n，得到一个新的方法 return x+42 ,方法名为f。不论有没有参数，都需要先声明新的方法
print(f(0))
print(f(1))
print(f(2))

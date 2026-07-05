a = [1,2,3,4,5,6,7,8,9]
l1 = [20,30]
a[len(a):]= l1  # 切片追加（空切片表示插入，非空切片表示先移除 后插入）
a.extend(l1) # 末位追加
print(a)

a.insert(1,100)
print(a)
#从列表中删除第一个值为 x 的元素。未找到指定元素时，触发 ValueError 异常。
a.remove(30)
print(a)
val = a.pop(1)
print(val)


count = a.count(20)
print(count)


a.sort()
print(a)

a.reverse()
print(a)
a.sort()
print(a)
b = a.copy()
print(b)
b[0] = 100
print(b)
squares = list(map(lambda x: x**2, range(10)))
print(squares)
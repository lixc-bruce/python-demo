#解包实参列表

# **  用来把实参从字典中解包出来，
def parrot(voltage,state='a stiff',action='voom'):
    print("-- This parrot wouldn't",action ,end=' ')
    print("if you put",voltage,"volt through it .",end=' ')
    print("E's",state,'!')
d = {"voltage": "four million", "state": "bleedin' demised", "action": "VOOM"}
parrot(**d)

# *号 用来把实参从元组或者列表中解包出来
lista = list(range(3,6))
print (lista)
args = [3,6]
listb = list(range(*args))
print(listb)




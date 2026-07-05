import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0,5,100)
y = x ** x
plt.plot(x,y,'r-',linewidth=3)
plt.show()
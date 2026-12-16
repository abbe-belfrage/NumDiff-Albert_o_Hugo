import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
import Classes

T = 5
M = 1500
N = 200
def g(x):
    return np.exp(-100 * (x - 0.5) ** 2)

tt = np.linspace (0, T, M + 1)
xx = np.linspace (0, 1, N + 1)

d = 0.01
PDE = Classes.ViscousBurger(0, T, g(xx[0:-1]), d)
tt, U = Classes.ViscousBurgerSolver(PDE, M, N).integrate()

[TT, XX] = np.meshgrid(tt, xx)

fig = plt.figure()
ax = fig.add_subplot(projection = '3d')
ax.plot_surface(TT, XX, U, cmap = 'viridis', label = f'g(x) = e^-(100(x-0.5)**2), d = {d}')
ax.view_init(90, 180, 0)
ax.set_xlabel('t')
ax.set_ylabel('x')
ax.set_zlabel('u')
plt.legend()
plt.show()
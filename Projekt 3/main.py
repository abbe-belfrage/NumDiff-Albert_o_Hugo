import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
import Classes

T = 1
M = 20
N = 100
L = 1
BCleft = Classes.Dirichlet(0)
BCright = Classes.Dirichlet(0)
def g(x):
    return -x * (1-x)

tt = np.linspace (0, T, M + 1)
xx = np.linspace (0, 1, N + 2)

PDE = Classes.DiffusionProblem(0, T, g(xx[1:-1]))
tt, U = Classes.CrankNicolson(PDE, M, N, L, BCleft, BCright).integrate()

[TT, XX] = np.meshgrid(tt, xx)

fig = plt.figure()
ax = fig.add_subplot(projection = '3d')
ax.plot_surface(TT, XX, U, cmap = 'viridis', label = f'delta_t / (delta_x) ^ 2 = {(N + 1) ** 2 / M}, g(x) = -x(1-x)')
ax.view_init(45, 135, 0)
ax.set_xlabel('t')
ax.set_ylabel('x')
ax.set_zlabel('u')
plt.legend()
plt.show()
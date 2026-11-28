import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib . pyplot as plt

class BC(object):
    def __init__(self, value):
        self.value = value

class Dirichlet(BC):
    def __init__(self, value):
        BC.__init__(self, value)

class Neumann(BC):
    def __init__(self, value):
        BC.__init__(self, value)

def FDMd2dx2(L, BCleft, BCright, N = 100):
    dx = L / N
    A = sp.sparse.diags([1, -2, 1], [-1, 0, 1], shape = (N, N))
    A = A.tocsr()
    A = 1 / (dx ** 2) * A
    BC_corr = np.zeros(N)
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Dirichlet):
        grid = np.linspace(0, L, N + 2)
        BC_corr[0] = BCleft.value / (dx ** 2)
        BC_corr[-1] = BCright.value / (dx ** 2)
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Neumann):                    #Approach 1 from lecture notes week3
        grid = np.linspace(dx, L, N)
        grid = np.concatenate((0, grid), axis = None)
        BC_corr[0] = BCleft.value / (dx ** 2)
        BC_corr[-1] = 2 * BCright.value / dx
        A[N - 1, N - 2] = 2 * A[N - 1, N -2]

    return dx, grid, A, BC_corr

# xx = np.linspace(0, L, N + 2)   # grid + boundary points
# x = xx [1:-1]                   # only the computational points

def f(grid):
    x = np.e ** grid
    return x

L = 3
N = 50
BC1 = Dirichlet(1)
BC2 = Dirichlet(np.e)

# def exact(x):                                 #Dirchlet-Neumann Homogenous
#     y = np.e ** x + (np.e-np.e**3) * x
#     return y

def exact(x):                                   #Dirichlet-Dirichlet Homogenous
    y = np.e ** x + (np.e-np.e**3) / 3 * x
    return y

(dx, grid, A, BCcorr) = FDMd2dx2(L, BC1, BC2, N)      # Task 2.2 - Plotting the solution

if isinstance(BC1, Dirichlet) & isinstance(BC2, Dirichlet):
    grid_comp = grid[1:-1]
    RHS = f(grid_comp) - BCcorr
    u = sp.sparse.linalg.spsolve(A, RHS)  
    u = np.concatenate((BC1.value, u), axis = None)
    u = np.concatenate((u, BC2.value), axis = None)

elif isinstance(BC1, Dirichlet) & isinstance(BC2, Neumann):
    grid_comp = grid[1:]
    RHS = f(grid_comp) - BCcorr
    u = sp.sparse.linalg.spsolve(A, RHS)  
    u = np.concatenate((BC1.value, u), axis = None)

plt.plot(grid, u, label = 'Approximative solution')
plt.plot(grid, exact(grid), label = 'Exact solution')
plt.title('y´´ = e^x, y(0) = 1, y(3) = e')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()

plt.show()

Ns = [10, 100, 1000, 10000]                   # Task 2.3 - showing second order convergence - global error
errs = np.zeros(0)
dxs = np.zeros(0)
for N in Ns:
    (dx, grid, A, BCcorr) = FDMd2dx2(L, BC1, BC2, N)     

    if isinstance(BC1, Dirichlet) & isinstance(BC2, Dirichlet):
        grid_comp = grid[1:-1]
        RHS = f(grid_comp) - BCcorr
        u = sp.sparse.linalg.spsolve(A, RHS)  
        u = np.concatenate((BC1.value, u), axis = None)
        u = np.concatenate((u, BC2.value), axis = None)
        exact_sol = exact(grid)
        global_err = np.linalg.norm(u[-2] - exact_sol[-2])
        errs = np.append(errs, global_err)
        dxs = np.append(dxs, dx)

    elif isinstance(BC1, Dirichlet) & isinstance(BC2, Neumann):
        grid_comp = grid[1:]
        RHS = f(grid_comp) - BCcorr
        u = sp.sparse.linalg.spsolve(A, RHS)  
        u = np.concatenate((BC1.value, u), axis = None)
        exact_sol = exact(grid)
        global_err = np.linalg.norm(u[-1] - exact_sol[-1])
        errs = np.append(errs, global_err)
        dxs = np.append(dxs, dx)

log_dxs = np.log(dxs)
log_errs = np.log(errs)
plt.plot(log_dxs, log_errs, label = 'Log-Log errors')
plt.legend()
plt.xlabel('ln(Delta x)')
plt.ylabel('ln(err)')

plt.show()
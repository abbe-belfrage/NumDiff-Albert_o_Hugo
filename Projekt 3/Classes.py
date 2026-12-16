import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

class BC(object):
    def __init__(self, value):
        self.value = value

class Dirichlet(BC):
    def __init__(self, value):
        BC.__init__(self, value)

class Neumann(BC):
    def __init__(self, value):
        BC.__init__(self, value)

        
class ivp: 
    def __init__(self, t0, T, y0):
        self.t0 = t0
        self.T = T
        self.y0 = y0

    def f(self, t, y):
        raise NotImplementedError

class DiffusionProblem(ivp):
    def __init__(self, t0, T, y0):
        super().__init__(t0, T, y0)

class DiffConvProblem(ivp):
    def __init__(self, t0, T, y0, a, d):
        super().__init__(t0, T, y0)
        self.a = a
        self.d = d

class AdvectionEquation(ivp):
    def __init__(self, t0, T, y0, a):
        super().__init__(t0, T, y0)
        self.a = a

class ViscousBurger(ivp):
    def __init__(self, t0, T, y0, d):
        super().__init__(t0, T, y0)
        self.d = d


class Solver:
    def __init__(self, ivp, N):
        self.ivp = ivp
        self.N = N
        self.u = np.atleast_1d(ivp.y0).astype(float)
        self.grid = np.linspace(ivp.t0, ivp.T, N + 1)
        self.h = (ivp.T - ivp.t0) / N

    def step(self, tn, un):
        raise NotImplementedError

class ExplicitEuler(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        return un + self.h * self.ivp.f(tn, un)

    def integrate(self):
            us = np.zeros((len(self.u), self.N + 1))
            for i in range(self.N):
                for j in range(len(self.u)):
                    us[j, i] = self.u[j]
                self.u = self.step(self.grid[i], self.u)
            for j in range(len(self.u)):
                us[j, self.N] = self.u[j]
            return self.grid, us

class ImplicitEuler(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)
        n = self.ivp.A.shape[0]
        mat = sp.sparse.eye(n).tocsr() - self.h * self.ivp.A
        self.inv_mat = sp.sparse.linalg.inv(mat).tocsr()

    def step(self, tn, un):
        return self.inv_mat @ un

    def integrate(self):
        us = np.zeros((len(self.u), self.N + 1))
        for i in range(self.N):
            for j in range(len(self.u)):
                us[j, i] = self.u[j]
            self.u = self.step(self.grid[i], self.u)
        for j in range(len(self.u)):
            us[j, self.N] = self.u[j]
        return self.grid, us

class TrapezoidalRule(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)
        n = self.ivp.A.shape[0]
        mat1 = sp.sparse.eye(n).tocsr() - self.h / 2 * self.ivp.A
        inv_mat1 = sp.sparse.linalg.inv(mat1).tocsr()
        mat2 = sp.sparse.eye(n).tocsr() + self.h / 2 * self.ivp.A
        self.mat = inv_mat1 @ mat2

    def step(self, tn, un):
        return self.mat @ un

    def integrate(self):
        us = np.zeros((len(self.u), self.N + 1))
        for i in range(self.N):
            for j in range(len(self.u)):
                us[j, i] = self.u[j]
            self.u = self.step(self.grid[i], self.u)
        for j in range(len(self.u)):
            us[j, self.N] = self.u[j]
        return self.grid, us

class DiffusionSolver(ExplicitEuler):
    def __init__(self, ivp, N_t, N_x, L, BCleft, BCright):
        super().__init__(ivp, N_t)
        self.N_x = N_x
        self.BCleft = BCleft
        self.BCright = BCright
        self.L = L
        N = self.N_x
        self.A = sp.sparse.diags([1, -2, 1], [-1, 0, 1], shape = (self.N_x, self.N_x))
        self.A = self.A.tocsr()
        if isinstance(BCleft, Dirichlet) & isinstance(BCright, Dirichlet):
            dx = L / (N+1)
            grid = np.linspace(0, L, N + 2)                                          
        if isinstance(BCleft, Dirichlet) & isinstance(BCright, Neumann):                    #Approach 1 from lecture notes week3
            dx = L / N
            grid = np.linspace(dx, L, N)                                                    #Modified to only handle homogenous BCs
            grid = np.concatenate((0, grid), axis = None) 
            self.A[N - 1, N - 2] = 2 * self.A[N - 1, N -2]                                  
        self.A = 1 / (dx ** 2) * self.A
 
    def step(self, tn, un):
        return un + self.h * self.A @ un

    def integrate(self):
        tt, us = super().integrate()
        zero_row = np.zeros((1, us.shape[1]))
        if isinstance(self.BCleft, Dirichlet) & isinstance(self.BCright, Dirichlet):
            us = np.vstack((zero_row, us, zero_row))
        if isinstance(self.BCleft, Dirichlet) & isinstance(self.BCright, Neumann):
            us = np.vstack((zero_row, us))
        return tt, us

class CrankNicolson(TrapezoidalRule):
    def __init__(self, ivp, N_t, N_x, L, BCleft, BCright):
        Solver.__init__(self, ivp, N_t)
        self.N_x = N_x
        self.BCleft = BCleft
        self.BCright = BCright
        self.L = L
        N = self.N_x
        self.A = sp.sparse.diags([1, -2, 1], [-1, 0, 1], shape = (self.N_x, self.N_x))
        self.A = self.A.tocsr()
        if isinstance(BCleft, Dirichlet) & isinstance(BCright, Dirichlet):
            dx = L / (N+1)
            grid = np.linspace(0, L, N + 2)                                          
        if isinstance(BCleft, Dirichlet) & isinstance(BCright, Neumann):                    #Approach 1 from lecture notes week3
            dx = L / N
            grid = np.linspace(dx, L, N)                                                    #Modified to only handle homogenous BCs
            grid = np.concatenate((0, grid), axis = None) 
            self.A[N - 1, N - 2] = 2 * self.A[N - 1, N -2]                                  
        self.A = 1 / (dx ** 2) * self.A

        n = self.A.shape[0]
        mat1 = sp.sparse.eye(n).tocsr() - self.h / 2 * self.A
        inv_mat1 = sp.sparse.linalg.inv(mat1).tocsr()
        mat2 = sp.sparse.eye(n).tocsr() + self.h / 2 * self.A
        self.mat = inv_mat1 @ mat2
 
    def step(self, tn, un):
        return self.mat @ un

    def integrate(self):
        tt, us = super().integrate()
        zero_row = np.zeros((1, us.shape[1]))
        if isinstance(self.BCleft, Dirichlet) & isinstance(self.BCright, Dirichlet):
            us = np.vstack((zero_row, us, zero_row))
        if isinstance(self.BCleft, Dirichlet) & isinstance(self.BCright, Neumann):
            us = np.vstack((zero_row, us))
        return tt, us

def FDMd2dx2(L, BCleft, BCright, N = 100):
    A = sp.sparse.diags([1, -2, 1], [-1, 0, 1], shape = (N, N))
    A = A.tocsr()
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Dirichlet):
        dx = L / (N+1)
        grid = np.linspace(0, L, N + 2)                                                 #Osäker på om det bör vara N+2 eller N+1. Se project instructions
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Neumann):                    #Approach 1 from lecture notes week3
        dx = L / N
        grid = np.linspace(dx, L, N)                                                    #I replace beta in with u_(N+1) in the notes from the project instructions
        grid = np.concatenate((0, grid), axis = None)                                   #I then use u_(N+1) = u_(N-1) + 2* delta_x * beta from lecture notes on approach one
        A[N - 1, N - 2] = 2 * A[N - 1, N -2]
    A = 1 / (dx ** 2) * A
    return dx, grid, A

def FDMddx(L, BCleft, BCright, N = 100):
    A = sp.sparse.diags([-1, 0, 1], [-1, 0, 1], shape = (N, N))                 #Se förel-anteckningar lv3
    A = A.tocsr()
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Dirichlet):
        dx = L / (N+1)
        grid = np.linspace(0, L, N + 2)                                                 
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Neumann):                    
        dx = L / N
        grid = np.linspace(dx, L, N)                                                    
        grid = np.concatenate((0, grid), axis = None)                                   
        #A[N - 1, N - 2] = 2 * A[N - 1, N -2]                       # Behöver korrigeras för ddx
    A = 1 / (2 * dx) * A
    return dx, grid, A

class DiffConvSolver(TrapezoidalRule):
    def __init__(self, ivp, N_t, N_x, L, BCleft, BCright):
        Solver.__init__(self, ivp, N_t)
        self.N_x = N_x
        self.BCleft = BCleft
        self.BCright = BCright
        self.L = L
        N = self.N_x
        dx, grid, T_deltax = FDMd2dx2(L, BCleft, BCright, N_x)
        self.T_deltax = T_deltax
        dx, grid, S_deltax = FDMddx(L, BCleft, BCright, N_x)
        self.S_deltax = S_deltax

        f_mat = self.h / 2 * (ivp.d * self.T_deltax - ivp.a * self.S_deltax)
        mat1 = sp.sparse.eye(N).tocsr() - f_mat
        inv_mat1 = sp.sparse.linalg.inv(mat1).tocsr()
        mat2 = sp.sparse.eye(N).tocsr() + f_mat
        self.mat = inv_mat1 @ mat2
 
    def step(self, tn, un):
        return self.mat @ un

    def integrate(self):
        tt, us = super().integrate()
        zero_row = np.zeros((1, us.shape[1]))
        if isinstance(self.BCleft, Dirichlet) & isinstance(self.BCright, Dirichlet):
            us = np.vstack((zero_row, us, zero_row))
        if isinstance(self.BCleft, Dirichlet) & isinstance(self.BCright, Neumann):
            us = np.vstack((zero_row, us))
        return tt, us

def LW_advection_t_step(U_nj, a, mu):
    return (a * mu / 2) * (1 + a * mu) * np.roll(U_nj, 1) + (1 - a ** 2 * mu ** 2) * U_nj - (a * mu / 2) * (1 - a * mu) * np.roll(U_nj, -1)

class LaxWendroffSolver(Solver):
    def __init__(self, ivp, N_t, N_x):
        super().__init__(ivp, N_t)
        self.N_x = N_x
        self.N_t = N_t
        self.dx = 1 / N_x
        self.grid_x = np.linspace(0, 1 - self.dx, N_x)
        self.mu = self.h / self.dx

    def integrate(self):
        Us = np.zeros((self.N_x, self.N_t + 1))
        Us[:, 0] = self.u
        for i in range(self.N_t):
            self.u = LW_advection_t_step(self.u, self.ivp.a, self.mu)
            Us[:, i + 1] = self.u
        Us = np.vstack((Us, Us[0:1, : ]))
        return self.grid, Us

def LW(U_nj, mu):
    U_nj_prev = np.roll(U_nj, 1)
    U_nj_next = np.roll(U_nj, -1)
    du = (U_nj_next - U_nj_prev) / 2
    d2u = (U_nj_next - 2 * U_nj + U_nj_prev)

    return U_nj - mu * U_nj * du + mu ** 2 * U_nj * du ** 2 + (1/2) * mu ** 2 * U_nj ** 2 * d2u

class ViscousBurgerSolver(Solver):
    def __init__(self, ivp, N_t, N_x):
        super().__init__(ivp, N_t)
        self.N_x = N_x
        self.N_t = N_t
        self.dx = 1 / N_x
        self.grid_x = np.linspace(0, 1 - self.dx, N_x)
        self.mu = self.h / self.dx

        T_dx = sp.sparse.diags([1, -2, 1], [-1, 0, 1], shape = (N_x, N_x)).tolil()
        T_dx[0, -1] = 1
        T_dx[-1, 0] = 1
        T_dx = 1 / (self.dx ** 2) * T_dx.tocsr()
        mat1 = sp.sparse.eye(N_x).tocsr() - self.ivp.d * self.h / 2 * T_dx
        mat2 = sp.sparse.eye(N_x).tocsr() + self.ivp.d * self.h / 2 * T_dx
        self.mat = sp.sparse.linalg.inv(mat1).tocsr() @ mat2

    def step(self, U):
        return self.mat @ LW(U, self.mu)

    def integrate(self):
        Us = np.zeros((self.N_x, self.N_t + 1))
        Us[:, 0] = self.u
        for i in range(self.N_t):
            self.u = self.step(self.u)
            Us[:, i + 1] = self.u
        Us = np.vstack((Us, Us[0:1, : ]))
        return self.grid, Us
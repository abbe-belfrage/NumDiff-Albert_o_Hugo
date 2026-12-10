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
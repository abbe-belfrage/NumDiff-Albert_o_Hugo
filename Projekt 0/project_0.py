import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

class ivp: 
    def __init__ (self, t0, T, y0):
        self.t0 = t0
        self.T = T
        self.y0 = y0
        return self

    def f (self, t, y):
        raise NotImplementedError

class LTE(ivp):
    def __init__(self, t0, T, y0, A):
        super().__init__(t0, T, y0)
        self.A = A

    def f(self, t0, y):            #Handles matrices correctly (hopefully, maybe)
        if np.ndim(self.A) > 1:
            return self.A @ y
        else: 
            return self.A * y

    def exact(self, t):             #Probably can't handle matrices
        return scipy.linalg.expm(t * self.A) @ self.y0

class Solver:
    def __init__(self, ivp, N):
        self.ivp = ivp
        self.N = N
        self.u = np.atleast_1d(ivp.y0).astype(float)
        self.grid = np.linspace(ivp.t0, ivp.T, N + 1)
        self.h = (ivp.T - ivp.t0) / N
        return self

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

class Evaluator:                               #Evaluates error for solver class when exact answer is known
    def __init__(self, ivp, solver_cls):
        self.ivp = ivp
        self.solver = solver_cls
      
    def errvstime(self, N, bool):               # Returns a tuple of t values and corresponding cumulative error
        errs = np.zeros(N + 1)                  # If bool = true returns relative error, else absolute error
        solver = self.solver(self.ivp, N)  
        ivp = self.ivp                                   #Initiating solver inside method
        h = solver.h
        for i in range(N):
            errs[i] = np.linalg.norm(solver.u - ivp.exact(h * i))
            solver.u = solver.step(h * i, solver.u)
        errs[N] = np.linalg.norm(solver.u - ivp.exact(h * N))
        if bool == False:
            return solver.grid, errs                               
        else: 
            for i in range(len(errs)):
                errs[i] = errs[i] / np.linalg.norm(ivp.exact(h*i))
            return solver.grid, errs

    def errvsh(self, Ns, bool):         # Takes array of different N and 
        final_errs = np.zeros(0)        # returns tuple of 1. global error at T for different N 2. grid sizes h for respective N
        grid_sizes = np.zeros(0)        # If bool = true returns absolute error, else relative error
        for N in Ns:
            solver = self.solver(self.ivp, N)
            ts, us = solver.integrate()
            final_u = us[len(us) - 1]
            final_y = self.ivp.exact(self.ivp.T)
            final_errs = np.append(final_errs, np.linalg.norm(final_u - final_y))
            grid_sizes = np.append(grid_sizes, solver.h)
        if bool == False:        
            return final_errs, grid_sizes
        if bool == True:
            new_errs = np.zeros(0)
            for err in final_errs:
                err = err / np.linalg.norm(final_y)
                new_errs = np.append(new_errs, err)
            return new_errs, grid_sizes




###Task 6###

# ivp = LTE(t0 = 0, T = 1, y0 = 2, A = -1)
# evaluator = Evaluator(ivp , ExplicitEuler)
# Ns = [10, 100, 1000]
# errs, grids = evaluator.errvsh(Ns, True)
# plt.plot(grids, errs)
# print(errs)
# ts, errs = evaluator.errvstime(N = 100, bool = True)
# plt.plot(ts, errs)

# plt.show()

###Task 1-5###
print(np.diag([-1, -2, -4]))
ivp = LTE(t0 = 0 , T = 1, y0 = np.array([1, 2, 4]) , A = np.diag([-1, -2, -4]))
solver = ExplicitEuler(ivp, N = 1000)
ts, us = solver.integrate()
print(us[0])
# Plot the approximations { u_n } vs . the temporal
# grid points { t_n }:
plt.plot(ts, us[0], color = 'blue', label = 'y0 = 1, exp -1')
plt.plot(ts, us[1], color = 'orange', label = 'y0 = 2, exp -2')
plt.plot(ts, us[2], color = 'red', label = 'y0 = 4, exp -4')
plt.legend()
plt.show()
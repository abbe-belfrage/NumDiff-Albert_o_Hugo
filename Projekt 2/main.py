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
    BC_corr = np.zeros(N)
    A = sp.sparse.diags([1, -2, 1], [-1, 0, 1], shape = (N, N))
    A = A.tocsr()
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Dirichlet):
        dx = L / (N+1)
        grid = np.linspace(0, L, N + 2)                                                 #Osäker på om det bör vara N+2 eller N+1. Se project instructions
        BC_corr[0] = BCleft.value / (dx ** 2)
        BC_corr[-1] = BCright.value / (dx ** 2)
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Neumann):                    #Approach 1 from lecture notes week3
        dx = L / N
        grid = np.linspace(dx, L, N)                                                    #I replace beta in with u_(N+1) in the notes from the project instructions
        grid = np.concatenate((0, grid), axis = None)                                   #I then use u_(N+1) = u_(N-1) + 2* delta_x * beta from lecture notes on approach one
        BC_corr[0] = BCleft.value / (dx ** 2)
        BC_corr[-1] = 2 * BCright.value / dx
        A[N - 1, N - 2] = 2 * A[N - 1, N -2]
    A = 1 / (dx ** 2) * A
    return dx, grid, A, BC_corr

def FDMSturmLiouville(a, b, BCleft, BCright, q, N = 100):
    A = sp.sparse.diags([1, -2, 1], [-1, 0, 1], shape = (N, N))
    A = A.tocsr()  
    BC_corr = np.zeros(N)   # Flyttade den hit //Hugo
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Dirichlet): 
        grid = np.linspace(a, b, N + 2)
        dx = (b - a) / (N+1)      
        
        BC_corr[0] = BCleft.value / (dx ** 2)
        BC_corr[-1] = BCright.value / (dx ** 2)                               
    if isinstance(BCleft, Dirichlet) & isinstance(BCright, Neumann):
        dx = (b - a) / N                   
        grid = np.linspace(a, b, N+1) #Ändrade från N+2 till N+1 //Hugo                                       
                                        
        BC_corr[-1] = 2 * BCright.value / dx
        A[N - 1, N - 2] = 2 * A[N - 1, N -2]
    for i in range(N): #Ändrade från range(N+2) till range(N)  då de olika storlekarna fuckade lite med allt//Hugo
        A[i, i] = A[i, i] - q(grid[i + 1]) * (dx ** 2) # Ändrade q(i * dx) * dx ** 2 så att den tar rätt grid point
    A = 1 / (dx ** 2) * A
    return dx, grid, A, BC_corr

### Task5 ###

# a = 0
# b = 1
# BC1 = Dirichlet(0)
# BC2 = Dirichlet(0) 
# N = 499
# num_states = 6 

# #Potential Barriärer
# def V(x):
#     return 0 # Task 5.2 

# def V(x):
#     return 700*(0.5-np.abs(x-0.5)) # Task 5.3 Triangelbarriär

# def V(x):
#     return 800 * (np.sin(2 * np.pi * x) ** 2) #Dubbel states

# def V(x):
#     return 1000 * (np.sin(3 * np.pi * x)**2) #Trippel states

# def V(x):
#     if x < 0.4 or x > 0.6:
#         return 0
#     else:
#         return 400 # Task 5.3 EGEN Barriär



# (dx, grid, A, BCcorr) = FDMSturmLiouville(a, b, BC1, BC2, V, N)

# E, psi = scipy.sparse.linalg.eigs(A, k = num_states, which = 'SM')

# E = -np.real(E)    # E = -lambda
# psi = np.real(psi) #Ta realdelen

# ind = np.argsort(E)      # sORTERAR ENERGIERNA OCH VÅGFUNKTIONERNA SÅ ATT DE ÄR I RÄTT ORDNING
# E = E[ind]
# psi = psi[:, ind]

# for k in range(num_states):
#     print(f'k={k}: E = {E[k]:.6f}')


# for k in range(num_states):
#     norm = np.sqrt(dx * np.sum(psi[:, k] ** 2)) # Normberäkning
#     psi[:, k] = psi[:, k] / norm

# # Fixa grid storleken o lägg in start o end värdena i psi
# psi = np.vstack([
#     np.full(num_states, BC1.value),
#     psi,
#     np.full(num_states, BC2.value)
# ])


# #Plottar dem

# C = 30   # Scaling factor for wave functions (adjust so waves don't overlap too much)
# D = 40   # Scaling factor for probability densities

# # 1. Vågfunktionerna psi_k(x)
# plt.figure()
# V_grid = np.array([V(x) for x in grid])
# plt.plot(grid, V_grid, 'k-', linewidth=2, label='V(x)')
# for k in range(num_states):
#     plt.plot(grid, C * psi[:, k] + E[k], label=f'k={k}')
# plt.xlabel('x')
# plt.ylabel('Energy E / Wave function')
# plt.title('Wave functions / Long potential wall')
# plt.legend()
# plt.show()

# # 2. Sannolikhetstätheterna abs(psi_k(x))^2 + Potential V(x)
# plt.figure()
# V_grid = np.array([V(x) for x in grid])
# plt.plot(grid, V_grid, 'k-', linewidth=2, label='V(x)') # V = 0 över hela här

# for k in range(num_states):
#     plt.plot(grid, D * (psi[:, k] ** 2) + E[k], label=f'k={k}')
#     plt.axhline(E[k], color='gray', linestyle='--', linewidth=0.4)
# plt.xlabel('x')
# plt.ylabel('Energy E / Probability density')
# plt.title('Probability densities / Long potential wall')
# plt.legend()
# plt.show()


# ### Task4 ###

a = 0
b = 1
BC1 = Dirichlet(0)
BC2 = Neumann(0)
N = 499
def q(x):
    return 0

(dx, grid, A, BCcorr) = FDMSturmLiouville(a, b, BC1, BC2, q, N)

E, V = scipy.sparse.linalg.eigs(A, k = 3, which = 'SM')
ind = np.argsort(np.abs(E))
E = E[ind]
V = V[:,ind]
print(V[:, 0])

def lambda_exact(k):
    return - (np.pi ** 2) * ((k  + 1/2) ** 2)

for i in range(3):
    print(f'Approximate value: {E[i]}')
print(f'Step length: {dx}')

plt.plot(grid, np.concatenate((BC1.value, V[:, 0]), axis=None), label = 'Eigenmode k=0') # Lägger till Första värdet o matriserna
plt.plot(grid, np.concatenate((BC1.value, V[:, 1]), axis=None), label = 'Eigenmode k=1')
plt.plot(grid, np.concatenate((BC1.value, V[:, 2]), axis=None), label = 'Eigenmode k=2')

plt.xlabel('x')
plt.ylabel('Value of Eigenmode')
plt.legend()
plt.show()

Ns = np.array([10, 100, 1000, 2000, 4000])
errs_lambda0 = np.zeros(0)
errs_lambda1 = np.zeros(0)
errs_lambda2 = np.zeros(0)
for N in Ns:
    (dx, grid, A, BCcorr) = FDMSturmLiouville(a, b, BC1, BC2, q, N)     
    
    E, V = scipy.sparse.linalg.eigs(A, k = 3, which = 'SM')
    ind = np.argsort(np.abs(E))
    E = E[ind]
    V = V[:,ind]
    err0 = np.linalg.norm(E[0] - lambda_exact(0))
    errs_lambda0 = np.append(errs_lambda0, err0)
    err1 = np.linalg.norm(E[1] - lambda_exact(1))
    errs_lambda1 = np.append(errs_lambda1, err1)
    err2 = np.linalg.norm(E[2] - lambda_exact(2))
    errs_lambda2 = np.append(errs_lambda2, err2)

log_Ns = np.log(Ns)
log_errs0 = np.log(errs_lambda0)
log_errs1 = np.log(errs_lambda1)
log_errs2 = np.log(errs_lambda2)
plt.plot(log_Ns, log_errs0, label = 'Log-Log Eigenvalue k=0 errors')
plt.plot(log_Ns, log_errs1, label = 'Log-Log Eigenvalue k=1 errors')
plt.plot(log_Ns, log_errs2, label = 'Log-Log Eigenvalue k=2 errors')
plt.legend()
plt.xlabel('ln(N)')
plt.ylabel('ln(err)')

# plt.show()




### TASK3 ###

########Step 1 - solving M´´ = q(x)

# L = 10 #m
# N = 999
# BC1 = Dirichlet(0)      #Given assumptions
# BC2 = Dirichlet(0) 
# def q(x):
#     return - 50 * 10 **3        # q(x) = -50 kN/m

# (dx, grid, A, BCcorr) = FDMd2dx2(L, BC1, BC2, N)


# grid_comp = grid[1:-1]
# RHS = q(grid_comp) - BCcorr
# M = sp.sparse.linalg.spsolve(A, RHS)  
# M = np.concatenate((BC1.value, M), axis = None)
# M = np.concatenate((M, BC2.value), axis = None)

# ###Step 2 - Solving u´´ = M(x) / (EI)

# L = 10 #m
# N = 999
# BC1 = Dirichlet(0)      #Given assumptions          
# BC2 = Dirichlet(0)      #Technically unnecessary but let us be thorough
# E = 1.9 * 10 ** 11 #N / m^2

# def I(x):
#     y = 10 ** (-3) * (3 - 2 * (np.cos(np.pi * x / L)**12))
#     return y

# def f(grid):
#     y = M[1:-1] / (I(grid) * E)             # M was off by one index
#     return y

# (dx, grid, A, BCcorr) = FDMd2dx2(L, BC1, BC2, N)

# grid_comp = grid[1:-1]
# RHS = f(grid_comp) - BCcorr
# u = sp.sparse.linalg.spsolve(A, RHS)  
# u = np.concatenate((BC1.value, u), axis = None)
# u = np.concatenate((u, BC2.value), axis = None)

# plt.plot(grid, u, label = 'Approximate Deflection (m)')
# plt.xlabel('Distance along the beam (m)')
# plt.ylabel('Deflection (m)')
# plt.legend()
# plt.show()
# print(min(u))

## TASK2 ###

# def f(grid):
#     x = np.e ** grid
#     return x

# L = 3
# N = 50
# BC1 = Dirichlet(1)
# BC2 = Dirichlet(np.e)

# # def exact(x):                                 #Dirichlet-Neumann Homogenous
# #     y = np.e ** x + (np.e-np.e**3) * x
# #     return y

# def exact(x):                                   #Dirichlet-Dirichlet Homogenous
#     y = np.e ** x + (np.e-np.e**3) / 3 * x
#     return y

# (dx, grid, A, BCcorr) = FDMd2dx2(L, BC1, BC2, N)      # Task 2.2 - Plotting the solution

# if isinstance(BC1, Dirichlet) & isinstance(BC2, Dirichlet):
#     grid_comp = grid[1:-1]
#     RHS = f(grid_comp) - BCcorr
#     u = sp.sparse.linalg.spsolve(A, RHS)  
#     u = np.concatenate((BC1.value, u), axis = None)
#     u = np.concatenate((u, BC2.value), axis = None)

# elif isinstance(BC1, Dirichlet) & isinstance(BC2, Neumann):
#     grid_comp = grid[1:]
#     RHS = f(grid_comp) - BCcorr
#     u = sp.sparse.linalg.spsolve(A, RHS)  
#     u = np.concatenate((BC1.value, u), axis = None)

# #plt.plot(grid, u, label = 'Approximative solution')
# plt.plot(grid, exact(grid), label = 'Exact solution')
# plt.title('y´´ = e^x, y(0) = 1, y(3) = e')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.legend()

# plt.show()

# Ns = [10, 100, 1000, 10000]                   # Task 2.3 - showing second order convergence - global error
# errs = np.zeros(0)
# dxs = np.zeros(0)
# for N in Ns:
#     (dx, grid, A, BCcorr) = FDMd2dx2(L, BC1, BC2, N)     

#     if isinstance(BC1, Dirichlet) & isinstance(BC2, Dirichlet):
#         grid_comp = grid[1:-1]
#         RHS = f(grid_comp) - BCcorr
#         u = sp.sparse.linalg.spsolve(A, RHS)  
#         u = np.concatenate((BC1.value, u), axis = None)
#         u = np.concatenate((u, BC2.value), axis = None)
#         err_rms = 0
#         for i in range(len(grid_comp) - 1):
#             err_rms = err_rms + np.linalg.norm(u[i+1] - exact(dx*(i+1))) ** 2 * dx
#         err_rms = np.sqrt(err_rms)
#         errs = np.append(errs, err_rms)
#         dxs = np.append(dxs, dx)

#     elif isinstance(BC1, Dirichlet) & isinstance(BC2, Neumann):
#         grid_comp = grid[1:]
#         RHS = f(grid_comp) - BCcorr
#         u = sp.sparse.linalg.spsolve(A, RHS)  
#         u = np.concatenate((BC1.value, u), axis = None)
#         err_rms = 0
#         for i in range(len(grid_comp) - 1):
#             err_rms = err_rms + np.linalg.norm(u[i+1] - exact(dx*(i+1))) ** 2 * dx
#         err_rms = np.sqrt(err_rms)
#         errs = np.append(errs, err_rms)
#         dxs = np.append(dxs, dx)

# log_dxs = np.log(dxs)
# log_errs = np.log(errs)
# plt.plot(log_dxs, log_errs, label = 'Log-Log errors')
# plt.plot(log_dxs, log_dxs *2, label = 'ref')
# plt.legend()
# plt.xlabel('ln(Delta x)')
# plt.ylabel('ln(err)')

# plt.show()
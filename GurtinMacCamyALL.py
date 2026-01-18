import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import quad

# ---------------------- PARAMETERS ---------------------
alpha = 2
a, b = -1, 1
N = 200

# Growth rate μ(t)
def mu(t):
    return 2 + np.sin(4*t)

# Initial value γ = S(0)
gamma = 1.0

# ---------------------- SUBSOLUTION ---------------------
def phi1(x):
    return np.sin((np.pi / 2) * (x + 1))

x_values = np.linspace(a, b, N)
phi_vals = phi1(x_values)
max_phi = np.max(phi_vals)

lambda1 = (np.pi / 2) ** 2
sigma = 1 / (lambda1 ** (alpha / (alpha - 1)) * max_phi)

def u_sub(x):
    return sigma * phi1(x)

u_sub_vals = u_sub(x_values)

# ---------------------- SUPERSOLUTION ---------------------
def w(x):
    return 0.5 * (1 - x**2)

w_vals = w(x_values)
max_w = np.max(w_vals)

c = max(sigma * lambda1 * max_phi, max_w)

def u_super(x):
    return c * w(x)

u_super_vals = u_super(x_values)

# ---------------------- NONLINEAR PROBLEM SOLUTION ---------------------
x_grid = np.linspace(a, b, N)
h = (b - a) / (N - 1)
M = N - 2

u_guess = 0.5 * (1 - x_grid[1:-1]**2)
tol = 1e-6
max_iter = 1000

diag = 2 * np.ones(M)
offdiag = -1 * np.ones(M - 1)
A = np.diag(diag) + np.diag(offdiag, k=1) + np.diag(offdiag, k=-1)

for iteration in range(max_iter):
    rhs = (h ** 2) * np.sqrt(u_guess)
    u_new = np.linalg.solve(A, rhs)
    if np.max(np.abs(u_new - u_guess)) < tol:
        break
    u_guess = u_new.copy()

u_nonlinear = np.zeros(N)
u_nonlinear[1:-1] = u_new

# ---------------------- EXACT S(t) FUNCTION ---------------------
def S_exact(t):
    I1, _ = quad(mu, 0, t)

    def inner_exp(tau):
        J, _ = quad(mu, 0, tau)
        return np.exp(-(1 - alpha) * J)

    I2, _ = quad(inner_exp, 0, t)

    S_val = np.exp((1 - alpha) * I1) * (gamma**(1 - alpha) + (alpha - 1) * I2)
    return S_val ** (1 / (1 - alpha))

# ---------------------- TIME-DEPENDENT DENSITY ---------------------
def v_density(x, t, u_sol):
    return S_exact(t) * np.sqrt(u_sol)

# ============================================================
# 2D PLOT: original sub/super/solution
# ============================================================

plt.figure(figsize=(10, 6))
plt.plot(x_values, u_sub_vals, label='Subsolution (Lower Bound)', color='blue', lw=2)
plt.plot(x_values, u_nonlinear, label='Computed Bacterial Density', color='red', lw=2)
plt.plot(x_values, u_super_vals, label='Supersolution (Upper Bound)', color='green', lw=2, linestyle='--')
plt.xlabel('Surface Position (x)')
plt.ylabel('Bacterial Density, u(x)')
plt.title('Bacterial Density Profile on Hospital Surface')
plt.grid(True)
plt.legend()
plt.show()

# ============================================================
# 2D PLOT: S(t)*sub, S(t)*solution, S(t)*super
# ============================================================

t_compare = 1.0
S_val = S_exact(t_compare)

u_sub_scaled = S_val * np.sqrt(u_sub_vals)
u_sol_scaled = S_val * np.sqrt(u_nonlinear)
u_sup_scaled = S_val * np.sqrt(u_super_vals)

plt.figure(figsize=(10, 6))
plt.plot(x_values, u_sub_scaled, label='S(t)*sqrt(subsolution)', color='blue', lw=2)
plt.plot(x_values, u_sol_scaled, label='S(t)*sqrt(solution)', color='red', lw=2)
plt.plot(x_values, u_sup_scaled, label='S(t)*sqrt(supersolution)', color='green', lw=2, linestyle='--')
plt.xlabel('Surface Position (x)')
plt.ylabel('Scaled Density')
plt.title(f'Time-Scaled Profiles at t = {t_compare}')
plt.grid(True)
plt.legend()
plt.show()

# ============================================================
# 2D PLOT: the full time-dependent solution v(x,t)
# ============================================================

t_solution = 1.0
v_sol = S_exact(t_solution) * np.sqrt(u_nonlinear)

plt.figure(figsize=(10, 6))
plt.plot(x_values, v_sol, color='purple', lw=2, label='v(x,t) = S(t)*sqrt(u(x))')
plt.xlabel('Surface Position (x)')
plt.ylabel('v(x,t)')
plt.title(f'Time-Dependent Solution v(x,t) at t = {t_solution}')
plt.grid(True)
plt.legend()
plt.show()

# ============================================================
# 3D PLOT: full time evolution of all three profiles
# ============================================================

t_points = np.linspace(0, 2, 50)
T, X = np.meshgrid(t_points, x_values, indexing='ij')

V_sub = np.zeros_like(T)
V_sol = np.zeros_like(T)
V_sup = np.zeros_like(T)

for i, t in enumerate(t_points):
    S_val = S_exact(t)
    V_sub[i, :] = S_val * np.sqrt(u_sub_vals)
    V_sol[i, :] = S_val * np.sqrt(u_nonlinear)
    V_sup[i, :] = S_val * np.sqrt(u_super_vals)

fig = plt.figure(figsize=(14, 8))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X, T, V_sol, cmap='viridis', alpha=0.85, edgecolor='none')
ax.plot_surface(X, T, V_sub, cmap='Blues', alpha=0.45, edgecolor='none')
ax.plot_surface(X, T, V_sup, cmap='Greens', alpha=0.45, edgecolor='none')

ax.set_xlabel('Surface Position (x)')
ax.set_ylabel('Time (t)')
ax.set_zlabel('Scaled Density')
ax.set_title('Time Evolution: Subsolution, Solution, Supersolution')

plt.show()

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ---------------------- PARAMETERS ---------------------
# In this model, the spatial variable 'x' represents a section of a hospital surface,
# where x in [-1,1]. The parameter values are chosen to model bacterial concentration.
alpha = 2  # Nonlinear exponent reflecting interaction intensity between bacteria
a, b = -1, 1  # Spatial domain corresponding to the region on the surface
N = 200  # Number of grid points for sufficient spatial resolution

# ---------------------- SUBSOLUTION ---------------------
# Define the first eigenfunction for the Laplacian on [-1,1]. This function is a building
# block to construct a lower bound (subsolution) for the bacterial density.
def phi1(x):
    return np.sin((np.pi / 2) * (x + 1))

x_values = np.linspace(a, b, N)
phi_vals = phi1(x_values)
max_phi = np.max(phi_vals)  # Maximum occurs at the central point (x = 0)

# Compute scaling based on the first eigenvalue
lambda1 = (np.pi / 2) ** 2  # First eigenvalue for the 1D Dirichlet Laplacian on [-1,1]
sigma = 1 / (lambda1 ** (alpha / (alpha - 1)) * max_phi)

# Subsolution: Provides a lower estimate for the bacterial density along the surface.
def u_sub(x):
    return sigma * phi1(x)
u_sub_vals = u_sub(x_values)

# ---------------------- SUPERSOLUTION ---------------------
# For the supersolution (upper bound) we solve a Poisson problem, representing a scenario
# where bacterial growth is maximized. This forms an upper limit on the density.
def w(x):
    return 0.5 * (1 - x**2)  # Explicit solution for a Poisson problem on [-1,1]
w_vals = w(x_values)
max_w = np.max(w_vals)

# Construct the supersolution constant 'c' to ensure u_super(x) is an upper bound.
c = max(sigma * lambda1 * max_phi, max_w)
def u_super(x):
    return c * w(x)
u_super_vals = u_super(x_values)

# ---------------------- NONLINEAR PROBLEM SOLUTION ---------------------
# Solve the nonlinear diffusion problem numerically using finite differences.
x_grid = np.linspace(a, b, N)
h = (b - a) / (N - 1)
M = N - 2  # Interior points (excluding boundaries)
# Use the Poisson solution as an initial guess; this corresponds to an initial contamination
# profile on the surface.
u_guess = 0.5 * (1 - x_grid[1:-1]**2)
tol = 1e-6
max_iter = 1000

# Build the tridiagonal matrix for the central difference scheme.
diag = 2 * np.ones(M)
offdiag = -1 * np.ones(M - 1)
A = np.diag(diag) + np.diag(offdiag, k=1) + np.diag(offdiag, k=-1)

# Fixed-point iteration for solving the nonlinear equation.
for iteration in range(max_iter):
    # The right-hand side incorporates the nonlinear growth (bacterial proliferation)
    rhs = (h ** 2) * np.sqrt(u_guess)
    u_new = np.linalg.solve(A, rhs)
    if np.max(np.abs(u_new - u_guess)) < tol:
        break
    u_guess = u_new.copy()
else:
    print("Warning: Iterative solver did not converge!")

# Assemble full solution including the zero boundary conditions (sterilized edges).
u_nonlinear = np.zeros(N)
u_nonlinear[1:-1] = u_new

# ---------------------- TIME-DEPENDENT FUNCTION ---------------------
# Define a function for the time evolution of the bacterial density v(x,t).
# The exponential term may mimic the effect of natural decay (or cleaning) over time.
def v_density(x, t, u_sol):
    return (np.exp(t / 2) * np.sqrt(u_sol)) / (2 * (1 + np.exp(t / 2)))

# ---------------------- PLOTTING ---------------------

# (A) 2D Plot: Stationary bacterial density profile along the surface.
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

# (B) 3D Plot: Evolution of bacterial density over time.
# The time interval here (e.g., t in [0,2]) could represent hours after contamination.
t_points = np.linspace(0, 2, 50)
T, X = np.meshgrid(t_points, x_values, indexing='ij')
V = (np.exp(T / 2) * np.sqrt(u_nonlinear[None, :])) / (2 * (1 + np.exp(T / 2)))

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, T, V, cmap='viridis', edgecolor='none', alpha=0.9)
ax.set_xlabel('Surface Position (x)')
ax.set_ylabel('Time (hours)')
ax.set_zlabel('Bacterial Density, v(x,t)')
ax.set_title('Temporal Evolution of Bacterial Density on a Hospital Surface')
fig.colorbar(surf, shrink=0.5, aspect=10)
plt.show()
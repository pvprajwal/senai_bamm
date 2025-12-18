import pybamm
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# --- 1. SETUP THE CORE BATTERY MODEL ---
model = pybamm.BaseModel("Combined Internal and External Stress SPM")

# Define variables
c_n = pybamm.Variable("Negative particle concentration", domain="negative particle")
c_p = pybamm.Variable("Positive particle concentration", domain="positive particle")

# Define spatial variables
r_n_dim = pybamm.SpatialVariable("r_n", domain="negative particle")
r_p_dim = pybamm.SpatialVariable("r_p", domain="positive particle")

# --- Parameters ---
# Electrodes
D_n, R_n, c_n_max, c_n0 = 3.9e-12, 1e-3, 3.6e4, 2.5e4
D_p, R_p, c_p_max, c_p0 = 1.2e-14, 1e-5, 3.5e2, 2.4e2
eps_s_n, L_n = 0.6, 10e-7
eps_s_p, L_p = 0.5, 10e-9
k_n, k_p = 1e-11, 1e-11

# Mechanical
E, nu, Omega = 1e10, 0.3, 3.497e-6

# Physical
F, R_const, T, alpha = 96485.33289, 8.314, 298.15, 0.5
theta = (Omega / (R_const * T)) * ((2 * E) / (9 * (1 - nu)))

# --- Electrochemistry ---
I_app = pybamm.Scalar(1.0)
a_s_n = 3 * eps_s_n / R_n
a_s_p = 3 * eps_s_p / R_p
j_n = I_app / (a_s_n * F * L_n)
j_p = -I_app / (a_s_p * F * L_p)

c_surf_n = pybamm.surf(c_n)
c_surf_p = pybamm.surf(c_p)

j0_n = k_n * F * c_surf_n**alpha * (c_n_max - c_surf_n)**alpha
j0_p = k_p * F * c_surf_p**alpha * (c_p_max - c_surf_p)**alpha

eta_n = (R_const * T) / (alpha * F) * pybamm.arcsinh(j_n / (2 * j0_n))
eta_p = (R_const * T) / (alpha * F) * pybamm.arcsinh(j_p / (2 * j0_p))

U_n = pybamm.Scalar(0.1) + 0.1 * c_surf_n / c_n_max
U_p = pybamm.Scalar(4.2) - 0.1 * c_surf_p / c_p_max
voltage = U_p - U_n + eta_p - eta_n

# --- 2. PRE-COMPUTE EXTERNAL MECHANICAL LOAD ---
# This section is identical to your first script. It calculates the external
# stress field and reduces it to a 1D time-series at a representative point.

# Material and geometric properties
h = 0.01
D_plate = E * h**3 / (12 * (1 - nu**2))
a = 1.0

# Time properties
p0, f = 1000, 1
omega = 2 * np.pi * f
t_max, Nt = 3600, 100
time_vec = np.linspace(0, t_max, Nt)

# Grid setup
N = 100
x_grid = np.linspace(0, a, N)
y_grid = np.linspace(0, a, N)
X, Y = np.meshgrid(x_grid, y_grid)
dx = x_grid[1] - x_grid[0]
dy = y_grid[1] - y_grid[0]

# Precompute time-dependent stress gradient
grad_stress_list = []
for t_val in time_vec:
    p_t = p0 * np.cos(omega * t_val)
    w = (p_t * a**4 / (D_plate * np.pi**6)) * (
        np.sin(np.pi * X / a) * np.sin(np.pi * Y / a)
        - (1/9) * np.sin(3*np.pi * X/a) * np.sin(np.pi * Y/a)
        - (1/9) * np.sin(np.pi * X/a) * np.sin(3*np.pi * Y/a)
    )
    w_xx = np.gradient(np.gradient(w, dx, axis=1), dx, axis=1)
    w_yy = np.gradient(np.gradient(w, dy, axis=0), dy, axis=0)
    
    # Hydrostatic stress is proportional to (w_xx + w_yy)
    sigma_h = - (E / (1 - nu)) * (h/2) * (w_xx + w_yy)
    
    # We need the gradient of the hydrostatic stress for the flux equation
    grad_sigma_h_x = np.gradient(sigma_h, dx, axis=1)
    grad_sigma_h_y = np.gradient(sigma_h, dy, axis=0)
    
    # For simplicity, we'll use the gradient magnitude at the center of the plate
    center_grad_mag = np.sqrt(grad_sigma_h_x[N//2, N//2]**2 + grad_sigma_h_y[N//2, N//2]**2)
    grad_stress_list.append(center_grad_mag)

grad_stress_data = np.array(grad_stress_list)

# --- 3. COUPLE EXTERNAL STRESS TO GOVERNING EQUATIONS ---

# Create an interpolation function for the external stress data
grad_stress_interp = interp1d(time_vec, grad_stress_data, fill_value="extrapolate")
# Wrap it in a pybamm.Function
external_grad_stress = pybamm.Function(grad_stress_interp, pybamm.t)

# Define the modified flux with the external stress term
N_chem_n = -D_n * (1 + theta * c_n) * pybamm.grad(c_n)
N_stress_n = - (D_n * Omega / (R_const * T)) * c_n * external_grad_stress
N_total_n = N_chem_n + N_stress_n
dc_n_dt = -pybamm.div(N_total_n)

N_chem_p = -D_p * (1 + theta * c_p) * pybamm.grad(c_p)
N_stress_p = - (D_p * Omega / (R_const * T)) * c_p * external_grad_stress
N_total_p = N_chem_p + N_stress_p
dc_p_dt = -pybamm.div(N_total_p)

model.rhs = {c_n: dc_n_dt, c_p: dc_p_dt}

# Boundary conditions must account for the modified flux
N_stress_surf_n = pybamm.surf(N_stress_n)
grad_c_surf_n = (j_n - N_stress_surf_n) / (-D_n * (1 + theta * c_surf_n))

N_stress_surf_p = pybamm.surf(N_stress_p)
grad_c_surf_p = (j_p - N_stress_surf_p) / (-D_p * (1 + theta * c_surf_p))

model.boundary_conditions = {
    c_n: {"left": (pybamm.Scalar(0), "Neumann"), "right": (grad_c_surf_n, "Neumann")},
    c_p: {"left": (pybamm.Scalar(0), "Neumann"), "right": (grad_c_surf_p, "Neumann")}
}

model.initial_conditions = {
    c_n: pybamm.Scalar(c_n0),
    c_p: pybamm.Scalar(c_p0)
}

# --- 4. DEFINE INTERNAL STRESSES AS MODEL VARIABLES ---
# This is the "internal stress" part, now calculated directly by PyBaMM.

c_tilda_n = c_n - c_n0
c_tilda_p = c_p - c_p0

# Integral over the whole particle volume
avg_c_tilda_n = (3 / R_n**3) * pybamm.Integral(r_n_dim**2 * c_tilda_n, r_n_dim)
avg_c_tilda_p = (3 / R_p**3) * pybamm.Integral(r_p_dim**2 * c_tilda_p, r_p_dim)

# Hydrostatic (mean) stress
sigma_h_n = (2 * Omega * E) / (9 * (1 - nu)) * (avg_c_tilda_n - c_tilda_n)
sigma_h_p = (2 * Omega * E) / (9 * (1 - nu)) * (avg_c_tilda_p - c_tilda_p)

# Tangential stress
sigma_t_n = (Omega * E) / (3 * (1 - nu)) * (avg_c_tilda_n + (c_tilda_n / 2))
sigma_t_p = (Omega * E) / (3 * (1 - nu)) * (avg_c_tilda_p + (c_tilda_p / 2))

# Radial stress
sigma_r_n = (2 * Omega * E) / (3 * (1 - nu)) * (avg_c_tilda_n - c_tilda_n)
sigma_r_p = (2 * Omega * E) / (3 * (1 - nu)) * (avg_c_tilda_p - c_tilda_p)


# --- 5. FINALIZE MODEL AND SOLVE ---
model.variables = {
    "Negative particle concentration": c_n,
    "Positive particle concentration": c_p,
    "Terminal voltage [V]": voltage,
    "Negative particle surface concentration": c_surf_n,
    "Positive particle surface concentration": c_surf_p,
    "External stress gradient [Pa/m]": external_grad_stress,
    "Internal tangential stress (neg) [Pa]": sigma_t_n,
    "Internal radial stress (neg) [Pa]": sigma_r_n,
    "Internal tangential stress (pos) [Pa]": sigma_t_p,
    "Internal radial stress (pos) [Pa]": sigma_r_p,
}

# Discretise and solve
geometry = {
    "negative particle": {"r_n": {"min": 0, "max": R_n}},
    "positive particle": {"r_p": {"min": 0, "max": R_p}}
}
var_pts = {"r_n": 20, "r_p": 20}
submesh_types = {k: pybamm.Uniform1DSubMesh for k in geometry}
mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
spatial_methods = {k: pybamm.FiniteVolume() for k in geometry}
disc = pybamm.Discretisation(mesh, spatial_methods)
disc.process_model(model)

solver = pybamm.ScipySolver()
solution = solver.solve(model, time_vec)

# --- 6. PLOT RESULTS ---
output_vars = [
    "Terminal voltage [V]",
    "External stress gradient [Pa/m]",
    "Negative particle surface concentration",
    "Positive particle surface concentration",
    "Internal tangential stress (neg) [Pa]",
    "Internal tangential stress (pos) [Pa]",
]
solution.plot(output_variables=output_vars)
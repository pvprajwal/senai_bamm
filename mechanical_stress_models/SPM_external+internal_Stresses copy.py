import pybamm
import numpy as np
import matplotlib.pyplot as plt

model = pybamm.BaseModel("Single Particle Model (Negative + Positive)")

c_e_n = pybamm.Variable("Concentration of Negative electrode", domain="negative particle")
c_e_p = pybamm.Variable("Concentration of Positive electrode", domain="positive particle")

r_neg = pybamm.SpatialVariable("r_n", domain="negative particle")
r_pos = pybamm.SpatialVariable("r_p", domain="positive particle")

D_n = pybamm.Scalar(3.9e-14)
R_n = pybamm.Scalar(10e-6)
c_e0_n = pybamm.Scalar(2.5e4)
eps_s_n = pybamm.Scalar(0.6)
L_n = pybamm.Scalar(50e-6)
c_n_max = pybamm.Scalar(3.6e4)
Omega_n = pybamm.Scalar(3.497e-6)

D_p = pybamm.Scalar(1.2e-14)
R_p = pybamm.Scalar(10e-6)
c_e0_p = pybamm.Scalar(2.4e4)
eps_s_p = pybamm.Scalar(0.5)
L_p = pybamm.Scalar(50e-6)
c_p_max = pybamm.Scalar(5.0e4)
Omega_p = pybamm.Scalar(3.497e-6)

F = pybamm.Scalar(96485.33289)
R_const = pybamm.Scalar(8.314)
T = pybamm.Scalar(298.15)
alpha = pybamm.Scalar(0.5)
k_p = pybamm.Scalar(1e-11)
k_n = pybamm.Scalar(1e-11)

E = pybamm.Scalar(210e9)
nu = pybamm.Scalar(0.3)
Omega = pybamm.Scalar(3.497e-6)

theta = (Omega / (R_const * T)) * ((2 * E * Omega) / 9 / (1 - nu))

c_surf_p = pybamm.surf(c_e_p)
c_surf_n = pybamm.surf(c_e_n)

j0_p = k_p * F * c_surf_p**alpha * (c_p_max - c_surf_p)**alpha
j0_n = k_n * F * c_surf_n**alpha * (c_n_max - c_surf_n)**alpha

I_app = pybamm.Scalar(5.0)

a_s_p = 3 * eps_s_p / R_p
a_s_n = 3 * eps_s_n / R_n

j_p = -I_app / (a_s_p * L_p)
j_n = I_app / (a_s_n * L_n)

eta_p = (R_const * T) / (alpha * F) * pybamm.arcsinh(j_p / (2 * j0_p))
eta_n = (R_const * T) / (alpha * F) * pybamm.arcsinh(j_n / (2 * j0_n))

def U_p(c): return pybamm.Scalar(4.2) - 0.1 * c / c_p_max
def U_n(c): return pybamm.Scalar(0.1) + 0.1 * c / c_n_max

voltage = U_p(c_surf_p) - U_n(c_surf_n) + eta_p - eta_n

p0 = 1000
f = 1
omega = 2 * np.pi * f
t_max = 3600
Nt = 100
time_numpy = np.linspace(0, t_max, Nt)

external_stress_function = pybamm.Interpolant(time_numpy, p0 * np.cos(omega * time_numpy), pybamm.Time())

flux_n = -D_n * (1 + theta * c_e_n) * pybamm.grad(c_e_n) + (D_n * Omega_n * c_e_n / (R_const * T)) * external_stress_function
dc_e_n_dt = -pybamm.div(flux_n)

flux_p = -D_p * (1 + theta * c_e_p) * pybamm.grad(c_e_p) + (D_p * Omega_p * c_e_p / (R_const * T)) * external_stress_function
dc_e_p_dt = -pybamm.div(flux_p)

model.rhs = {c_e_n: dc_e_n_dt, c_e_p: dc_e_p_dt}

model.initial_conditions = {c_e_n: c_e0_n, c_e_p: c_e0_p}

grad_surf_n = -j_n / (F * D_n * (1 + theta * c_surf_n))
grad_surf_p = -j_p / (F * D_p * (1 + theta * c_surf_p))

model.boundary_conditions = {
    c_e_n: {"left": (pybamm.Scalar(0), "Neumann"), "right": (grad_surf_n, "Neumann")},
    c_e_p: {"left": (pybamm.Scalar(0), "Neumann"), "right": (grad_surf_p, "Neumann")},
}

c_tilda_n = c_e_n - c_e0_n
int_full_n = pybamm.Integral(r_neg**2 * c_tilda_n, r_neg)
int_local_n = pybamm.Integral(r_neg**2 * c_tilda_n, r_neg)

sigma_r_n = (2 * Omega * E) / (3 * (1 - nu)) * ((1 / R_n**3) * int_full_n - (1 / r_neg**3) * int_local_n)
sigma_t_n = (Omega * E) / (3 * (1 - nu)) * ((2 / R_n**3) * int_full_n + (1 / r_neg**3) * int_local_n - c_tilda_n)

c_tilda_p = c_e_p - c_e0_p
int_full_p = pybamm.Integral(r_pos**2 * c_tilda_p, r_pos)
int_local_p = pybamm.Integral(r_pos**2 * c_tilda_p, r_pos)

sigma_r_p = (2 * Omega * E) / (3 * (1 - nu)) * ((1 / R_p**3) * int_full_p - (1 / r_pos**3) * int_local_p)
sigma_t_p = (Omega * E) / (3 * (1 - nu)) * ((2 / R_p**3) * int_full_p + (1 / r_pos**3) * int_local_p - c_tilda_p)

model.variables = {
    "Concentration of Negative electrode": c_e_n,
    "Concentration of Positive electrode": c_e_p,
    "Negative electrode radial stress": sigma_r_n,
    "Negative electrode tangential stress": sigma_t_n,
    "Positive electrode radial stress": sigma_r_p,
    "Positive electrode tangential stress": sigma_t_p,
    "Terminal voltage [V]": voltage,
}

geometry = {
    "negative particle": {"r_n": {"min": pybamm.Scalar(0), "max": R_n}},
    "positive particle": {"r_p": {"min": pybamm.Scalar(0), "max": R_p}},
}

submesh_types = {
    "negative particle": pybamm.Uniform1DSubMesh,
    "positive particle": pybamm.Uniform1DSubMesh,
}

var_pts = {"r_n": 20, "r_p": 20}

spatial_methods = {
    "negative particle": pybamm.FiniteVolume(),
    "positive particle": pybamm.FiniteVolume(),
}

mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
disc = pybamm.Discretisation(mesh, spatial_methods)
disc.process_model(model)

solver = pybamm.ScipySolver()
solution = solver.solve(model, time_numpy)

c_e_n_sol = solution["Concentration of Negative electrode"]
c_e_p_sol = solution["Concentration of Positive electrode"]

fig, axs = plt.subplots(2, 2, figsize=(12, 8))

axs[0,0].set_title("Negative Electrode Surface Concentration vs Time")
axs[0,0].plot(solution.t, c_e_n_sol(solution.t, r=R_n.value))
axs[0,0].set_xlabel("Time [s]")
axs[0,0].set_ylabel("Concentration [mol/m^3]")

axs[0,1].set_title("Negative Electrode Concentration at t = 1000 s")
r_n_vals = np.linspace(0, R_n.value, 100)
axs[0,1].plot(r_n_vals, c_e_n_sol(1000, r=r_n_vals))
axs[0,1].set_xlabel("r_n")
axs[0,1].set_ylabel("Concentration [mol/m^3]")

axs[1,0].set_title("Positive Electrode Surface Concentration vs Time")
axs[1,0].plot(solution.t, c_e_p_sol(solution.t, r=R_p.value))
axs[1,0].set_xlabel("Time [s]")
axs[1,0].set_ylabel("Concentration [mol/m^3]")

axs[1,1].set_title("Positive Electrode Concentration at t = 1000 s")
r_p_vals = np.linspace(0, R_p.value, 100)
axs[1,1].plot(r_p_vals, c_e_p_sol(1000, r=r_p_vals))
axs[1,1].set_xlabel("r_p")
axs[1,1].set_ylabel("Concentration [mol/m^3]")

plt.tight_layout()
plt.show()

solution.plot(output_variables=[
    "Concentration of Negative electrode",
    "Concentration of Positive electrode",
    "Terminal voltage [V]",
    "Negative electrode radial stress",
    "Negative electrode tangential stress",
    "Positive electrode radial stress",
    "Positive electrode tangential stress",
])
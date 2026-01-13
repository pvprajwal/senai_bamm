import pybamm
import numpy as np
import matplotlib.pyplot as plt

model = pybamm.BaseModel("Single Particle Model (Negative + Positive)")

# Define variables
c_e_n = pybamm.Variable("Concentration of Negative particle", domain="negative particle")
c_e_p = pybamm.Variable("Concentration of Positive particle", domain="positive particle")


# 1. Define spatial variable
r_neg = pybamm.SpatialVariable("r_n", domain="negative particle")
r_pos = pybamm.SpatialVariable("r_p", domain="positive particle")

# Parameters for negative electrode
D_n = 3.9e-12      # m^2/s
R_n = 1e-3         # m
c_e0_n = 2.5e4     # mol/m^3
eps_s_n = 0.6
L_n = 10e-7
c_n_max = 3.6e4

l_s = 1e-4 
L_z = 1e-4

# Parameters for positive electrode
D_p = 1.2e-14      # m^2/s
R_p = 1e-5         # m
c_e0_p = 2.4e2     # mol/m^3
eps_s_p = 0.5
L_p = 10e-9
c_p_max = 3.5e2



# Constants
F = 96485.33289    # C/mol
R_const = 8.314  # J/mol·K
T = 298.15       # K
alpha = 0.5      # typical value

k_p = 1e-11      # example reaction rate constants (adjust)
k_n = 1e-11


E = 1e10                       
nu = 0.3                          
Omega = 3.497e-6      

theta = (Omega / (R_const * T)) * ((2 * E) / 9 / (1 - nu))                # θ = (Ω/RT)[(2E)/9(1−ν)]


c_surf_p = pybamm.surf(c_e_p)
c_surf_n = pybamm.surf(c_e_n)

j0_p = k_p * F * c_surf_p**alpha * (c_p_max - c_surf_p)**alpha
j0_n = k_n * F * c_surf_n**alpha * (c_n_max - c_surf_n)**alpha

I_app = pybamm.Scalar(1.0)  # Applied current in A  

# surface area per unit volume (approximate): a_s = 3 * eps_s / R
a_s_p = 3 * eps_s_p / R_p
a_s_n = 3 * eps_s_n / R_n

j_p = -I_app / (a_s_p * F * L_p)
j_n = I_app / (a_s_n * F * L_n)

eta_p = (R_const * T) / (alpha * F) * pybamm.arcsinh(j_p / (2 * j0_p))
eta_n = (R_const * T) / (alpha * F) * pybamm.arcsinh(j_n / (2 * j0_n))

def U_p(c): return pybamm.Scalar(4.2) - 0.1 * c / c_p_max
def U_n(c): return pybamm.Scalar(0.1) + 0.1 * c / c_n_max

voltage = U_p(c_surf_p) - U_n(c_surf_n) + eta_p - eta_n





# Governing equations

# dc_e_n_dr = pybamm.grad(c_e_n)
# d2c_e_n_dr2 = pybamm.div(pybamm.grad(c_e_n))
# dc_e_n_dt = D_n * (d2c_e_n_dr2 + 2 / r_neg * dc_e_n_dr + theta * dc_e_n_dr**2 + theta * c_e_n * (d2c_e_n_dr2 + 2 / r_neg * dc_e_n_dr))
# # dc_e_n_dt = -pybamm.div(-D_n * (1 + theta * c_e_n) * dc_e_n_dr)

# dc_e_p_dr = pybamm.grad(c_e_p) # grad evaluates at the edges (21)
# d2c_e_p_dr2 = pybamm.div(pybamm.grad(c_e_p)) # div takes the values at edges at evaluates at nodes (20)
# dc_e_p_dt = D_p * (d2c_e_p_dr2 + 2 / r_pos * dc_e_p_dr + theta * dc_e_p_dr**2 + theta * c_e_p * (d2c_e_p_dr2 + 2 / r_pos * dc_e_p_dr))

# FLUX on edges (21)
N_n = D_n * (1 + theta * c_e_n) * pybamm.grad(c_e_n)
N_p = D_p * (1 + theta * c_e_p) * pybamm.grad(c_e_p)

#pybam div
dc_e_n_dt = pybamm.div(N_n)
dc_e_p_dt = pybamm.div(N_p)

model.rhs = {c_e_n: dc_e_n_dt,
             c_e_p: dc_e_p_dt}

# print("DEBUG: ", type(dc_e_p_dt), dc_e_p_dt)

# model.rhs = {c_e_n: dc_e_n_dt,
#              c_e_p: dc_e_p_dt}


model.initial_conditions = {
    c_e_n: pybamm.PrimaryBroadcast(c_e0_n, "negative particle", "primary"),
    c_e_p: pybamm.PrimaryBroadcast(c_e0_p, "positive particle", "primary"),
}




# 7. Boundary conditions (Eq. 27)
# J = -D(1 + θc) ∂c/∂r = i_n / F at r = r_0
grad_surf_n = -j_n / (F * D_n * (1 + theta * c_surf_n))
grad_surf_p = -j_p / (F * D_p * (1 + theta * c_surf_p))

model.boundary_conditions = {
    c_e_n: {
        "left": (pybamm.Scalar(0), "Neumann"),  # symmetry at r = 0
        "right": (grad_surf_n, "Neumann")          # imposed current flux at r = r_0
    },
    c_e_p: {
        "left": (pybamm.Scalar(0), "Neumann"),  # symmetry at r = 0
        "right": (grad_surf_p, "Neumann")          # imposed current flux at r = r_0
    }
}

# Discharge capacities
Q_n = pybamm.Scalar(F * eps_s_n * L_n) * (pybamm.Scalar(c_n_max) - c_e_n)
Q_p = pybamm.Scalar(F * eps_s_p * L_p) * (pybamm.Scalar(c_p_max) - c_e_p)


# Model variables
model.variables = {
    # Negative electrode
    "Concentration of Negative particle": c_e_n,
    # "Flux of Lithium ions in Negative electrode": dc_e_n_dr,
    "Rate of change of concentration in negative electrode": dc_e_n_dt,
    "Discharge capacity (negative) [A.h]": Q_n,
    #"Total lithium in negative electrode [mol]": pybamm.Scalar(F * eps_s_n * L_n) * (pybamm.Scalar(c_n_max) - c_e_n),
    #"Total lithium capacity (negative) [A.h]": pybamm.Scalar(F * eps_s_n * L_n * c_n_max),
    "Negative electrode overpotential [V]": eta_n,


    # Positive electrode
    "Concentration of Positive particle": c_e_p,
    # "Flux of Lithium ions in Positive electrode": dc_e_p_dr,
    "Rate of change of concentration in positive electrode": dc_e_p_dt,
    "Discharge capacity (positive) [A.h]": Q_p,
    #"Total lithium in positive electrode [mol]": pybamm.Scalar(F * eps_s_p * L_p) * (pybamm.Scalar(c_p_max) - c_e_p),
    #"Total lithium capacity (positive) [A.h]": pybamm.Scalar(F * eps_s_p * L_p * c_p_max),
    "Positive electrode overpotential [V]": eta_p,

    
    "Terminal voltage [V]": voltage,
}


# Geometry
geometry = {
    "negative particle": {"r_n": {"min": 0, "max": R_n}},
    "positive particle": {"r_p": {"min": 0, "max": R_p}},
    #"separator": {l_s:}
    "current collector": {
        "z": {"min": 0, "max": L_z},
    },
}

# Mesh & discretisation
submesh_types = {
    "negative particle": pybamm.Uniform1DSubMesh,
    "positive particle": pybamm.Uniform1DSubMesh,
    "current collector": pybamm.Uniform1DSubMesh,  
}

var_pts = {
    "r_n": 20,
    "r_p": 20,
    "z": 10,
}


spatial_methods = {
    "negative particle": pybamm.FiniteVolume(),
    "positive particle": pybamm.FiniteVolume(),
    "current collector": pybamm.FiniteVolume(),
}

mesh = pybamm.Mesh(geometry, submesh_types, var_pts)
disc = pybamm.Discretisation(mesh, spatial_methods)
disc.process_model(model)

# Solve
solver = pybamm.ScipySolver()
t = np.linspace(0, 3600, 100)
solution = solver.solve(model, t)

# Check and extract
if isinstance(solution, list):
    solution = solution[0]
if solution is None:
    raise RuntimeError("Solver did not return a solution.")

# Extract variables
c_e_n_sol = solution["Concentration of Negative particle"]
c_e_p_sol = solution["Concentration of Positive particle"]
r_n_vals = np.linspace(0, R_n, 100)
r_p_vals = np.linspace(0, R_p, 100)

# Evaluate c_tilda at all r and t
c_e_n_array = c_e_n_sol(solution.t, r=r_n_vals)
c_e_p_array = c_e_p_sol(solution.t, r=r_p_vals)

c_tilda_n_array = c_e_n_array - c_e0_n
c_tilda_p_array = c_e_p_array - c_e0_p


# Numerical integral using trapezoidal rule for each time step
int_0_to_Rn_array = np.trapz(r_n_vals**2 * c_tilda_n_array, r_n_vals, axis=1)
int_0_to_Rp_array = np.trapz(r_p_vals**2 * c_tilda_p_array, r_p_vals, axis=1)

# Use broadcasted r_n_vals**3
r3_n = r_n_vals[-1]**3
r3_p = r_p_vals[-1]**3

sigma_r_n_array = (2 * Omega * E) / (3 * (1 - nu)) * (-1 / r3_n * int_0_to_Rn_array)
sigma_t_n_array = (Omega * E) / (3 * (1 - nu)) * ((2 / r3_n) * int_0_to_Rn_array - c_tilda_n_array[:, -1])  # surface
sigma_h_n_array = (Omega * E) / (9 * (1 - nu)) * ((3 / r3_n) * int_0_to_Rn_array - c_tilda_n_array[:, -1])

sigma_r_p_array = (2 * Omega * E) / (3 * (1 - nu)) * (-1 / r3_p * int_0_to_Rp_array)
sigma_t_p_array = (Omega * E) / (3 * (1 - nu)) * ((2 / r3_p) * int_0_to_Rp_array - c_tilda_p_array[:, -1])  # surface
sigma_h_p_array = (Omega * E) / (9 * (1 - nu)) * ((3 / r3_p) * int_0_to_Rp_array - c_tilda_p_array[:, -1])


fig, axs = plt.subplots(2, 2, figsize=(12, 8))

axs[0,0].set_title("Negative Electrode Surface Concentration vs Time")
axs[0,0].plot(solution.t, c_e_n_sol(solution.t, r=R_n))
axs[0,0].set_xlabel("Time [s]")
axs[0,0].set_ylabel("Concentration at surface (r = R) [mol/m^3]")

axs[0,1].set_title("Negative Electrode Concentration at t = 1000 s")
axs[0,1].plot(r_n_vals, c_e_n_sol(1000, r=r_n_vals))
axs[0,1].set_xlabel("r_n")
axs[0,1].set_ylabel("Concentration at t = 1000 s [mol/m^3]")


axs[1,0].set_title("Positive Electrode Surface Concentration vs Time")
axs[1,0].plot(solution.t, c_e_p_sol(solution.t, r=R_p))
axs[1,0].set_xlabel("Time [s]")
axs[1,0].set_ylabel("Concentration at surface (r = R) [mol/m^3]")


axs[1,1].set_title("Positive Electrode Concentration at t = 1000 s")
axs[1,1].plot(r_p_vals, c_e_p_sol(1000, r=r_p_vals))
axs[1,1].set_xlabel("r_p")
axs[1,1].set_ylabel("Concentration at t = 1000 s [mol/m^3]")



plt.tight_layout()
plt.show()




# Plot extra variables from solution
solution.plot(output_variables=[
    #"Total lithium in negative electrode [mol]",
    #"Total lithium capacity (negative) [A.h]",
    "Discharge capacity (negative) [A.h]",
    #"Total lithium in positive electrode [mol]",
    #"Total lithium capacity (positive) [A.h]",
    "Discharge capacity (positive) [A.h]",
    "Terminal voltage [V]",
    "Positive electrode overpotential [V]",
    "Negative electrode overpotential [V]"]
)

# Plot for internal stress

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Surface Tangential Stress During Discharge")

# Plot for Negative Electrode
ax1.plot(solution.t, sigma_t_n_array)
ax1.set_title("Negative Electrode")
ax1.set_xlabel("Time [s]")
ax1.set_ylabel("Tangential Stress [Pa]")
ax1.ticklabel_format(style='sci', axis='y', scilimits=(0,0))


# Plot for Positive Electrode
ax2.plot(solution.t, sigma_t_p_array)
ax2.set_title("Positive Electrode")
ax2.set_xlabel("Time [s]")
ax2.set_ylabel("Tangential Stress [Pa]")
ax2.ticklabel_format(style='sci', axis='y', scilimits=(0,0))


plt.tight_layout()
plt.show()
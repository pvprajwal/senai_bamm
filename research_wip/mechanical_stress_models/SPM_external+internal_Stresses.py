import pybamm
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Set up the single-particle model based on the paper ---
model = pybamm.BaseModel("Intercalation Stress Model")

# --- 2. Define Parameters from the Research Paper (Table II) ---
# Constants
R_const = 8.314  # Gas constant [J/mol·K]
T = 298.15       # Temperature [K]
F = 96485.33     # Faraday's constant [C/mol]

# Material properties for LiMn₂O₄
E = pybamm.Scalar(10e9)              # Young's modulus [Pa]
nu = pybamm.Scalar(0.3)                # Poisson's ratio
Omega = pybamm.Scalar(3.497e-6)      # Partial molar volume [m³/mol]
D = pybamm.Scalar(7.08e-15)          # Diffusion coefficient [m²/s]
c_max = pybamm.Scalar(2.29e4)        # Max concentration [mol/m³]

# Particle and operating parameters
R_p = pybamm.Scalar(5e-6)            # Particle radius [m], matches 3D sim in paper
i_app = pybamm.Scalar(2.0)           # Applied surface current density [A/m²], matches 3D sim

# Initial concentration (corresponds to a nearly empty particle, y=0)
# Set to a small non-zero value to avoid numerical issues at t=0
c_0 = pybamm.Scalar(1e-2) * c_max

# --- 3. Define Variables and Spatial Domain ---
c = pybamm.Variable("Concentration [mol/m³]", domain="positive particle")
r = pybamm.SpatialVariable("r", domain="positive particle", coord_sys="spherical")

# --- 4. Implement the Governing Equations from the Paper ---

# Concentration change from initial stress-free state (Eq. 2)
c_tilda = c - c_0

# To calculate stress, we need integrals of concentration (Eq. 22 & 23)
# Integral of c̃*r² from 0 to r
integral_0_to_r = pybamm.Integral(c_tilda * r**2, r)
# Integral of c̃*r² from 0 to R_p (particle radius)
# pybamm.BoundaryValue gets the value of the integral at the surface
integral_0_to_R = pybamm.BoundaryValue(integral_0_to_r, "right")

# Radial stress (Eq. 22)
# Added a small epsilon to r³ to avoid division by zero at the center r=0
sigma_r = (2 * Omega * E) / (3 * (1 - nu)) * (
    (1 / R_p**3) * integral_0_to_R - (1 / (r**3 + 1e-20)) * integral_0_to_r
)

# Tangential stress (Eq. 23)
sigma_t = (Omega * E) / (3 * (1 - nu)) * (
    (2 / R_p**3) * integral_0_to_R + (1 / (r**3 + 1e-20)) * integral_0_to_r - c_tilda
)

# Hydrostatic stress (Eq. 25)
sigma_h = (sigma_r + 2 * sigma_t) / 3

# Species flux 'J' (Eq. 13)
# Flux is driven by concentration gradient and stress gradient
grad_c = pybamm.grad(c)
grad_sigma_h = pybamm.grad(sigma_h)
J = -D * (grad_c - (Omega * c / (R_const * T)) * grad_sigma_h)

# Conservation of species (Eq. 14)
# dc/dt = -div(J)
model.rhs = {c: -pybamm.div(J)}

# --- 5. Set Boundary and Initial Conditions ---
model.boundary_conditions = {
    c: {
        "left": (pybamm.Scalar(0), "Neumann"),  # Zero flux at the center
        "right": (i_app / F, "Neumann")        # Applied flux at the surface (Eq. 16)
    }
}

model.initial_conditions = {c: c_0}

# --- 6. Define Model Variables for Plotting ---
model.variables = {
    "Concentration [mol/m³]": c,
    "Concentration [dimensionless]": c / c_max,
    "Radial stress [MPa]": sigma_r / 1e6,
    "Tangential stress [MPa]": sigma_t / 1e6,
    "Hydrostatic stress [MPa]": sigma_h / 1e6,
    "Species flux [mol/m²/s]": J,
    "Radius [um]": r * 1e6,
}

# --- 7. Setup Geometry, Discretise, and Solve ---
geometry = {
    "positive particle": {"r": {"min": pybamm.Scalar(0), "max": R_p}}
}
submesh_types = {"positive particle": pybamm.Uniform1DSubMesh}
var_pts = {"r": 50} # Number of points in the radial direction
mesh = pybamm.Mesh(geometry, submesh_types, var_pts)

spatial_methods = {"positive particle": pybamm.FiniteVolume()}
disc = pybamm.Discretisation(mesh, spatial_methods)
disc.process_model(model)

# Solve until the surface concentration reaches 99% of max
# This avoids the simulation running for too long
solver = pybamm.ScipySolver()
t_end = 8000 # Simulation time in seconds
t_eval = np.linspace(0, t_end, 200)

# Define a termination event to stop when the particle is full
# This matches the paper's method of stopping the simulation
event = pybamm.Event(
    "Maximum concentration reached",
    pybamm.surf(c) - 0.99 * c_max,
    pybamm.EventType.TERMINATION
)

solution = solver.solve(model, t_eval, events=[event])


# --- 8. Plot the Results ---
# The solution object has a quick plot method
solution.plot([
    "Concentration [dimensionless]",
    "Radial stress [MPa]",
    "Tangential stress [MPa]",
    "Hydrostatic stress [MPa]",
    "Radius [um]"
    ]
)
import numpy as np
import skfem
from skfem.models.elasticity import linear_stress, lame_parameters
from scipy.sparse.linalg import spsolve

# 1. Geometry and Mesh
# Note: scikit-fem expects nodes in (dimensions, n_nodes) shape, so we transpose.
nodes = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
], dtype=float).T
# Connectivity needs to be (n_vertices, n_elements)
tets = np.array([[0, 1, 2, 3]], dtype=int).T

mesh = skfem.MeshTet(nodes, tets)

# 2. Material Properties
E, nu = 210e9, 0.3
# Use a helper from scikit-fem to define the stress tensor function
stress = linear_stress(*lame_parameters(E, nu))

# 3. Define the Finite Element Basis and Weak Forms
# Use a vector-valued element for 3D elasticity
element = skfem.ElementVectorH1(skfem.ElementTetP1())
basis = skfem.Basis(mesh, element)

# Define the weak form of the elasticity equation using skfem decorators
# This replaces manual B-matrix and Ke calculations
@skfem.BilinearForm
def stiffness_form(u, v, w):
    """LHS of the weak form: ∫ σ(u):ε(v) dV"""
    return skfem.helpers.inner(stress(skfem.helpers.sym_grad(u)),
                               skfem.helpers.sym_grad(v))

@skfem.LinearForm
def body_force_form(v, w):
    """RHS of the weak form: ∫ f⋅v dV"""
    body_force = np.array([0, -9.81e3, 0])
    return skfem.helpers.dot(body_force, v)

# 4. Assemble the Global System
# scikit-fem handles the entire assembly loop automatically
K = skfem.asm(stiffness_form, basis)
F = skfem.asm(body_force_form, basis)

# 5. Apply Boundary Conditions
# To get a unique solution, we must prevent all rigid body motion
# (3 translations, 3 rotations). Fixing only one node is not enough.
# We fix node 0 completely, plus one DOF on two other nodes to stop rotation.
# Dofs are ordered [u0x, u0y, u0z, u1x, u1y, u1z, ...]
fixed_dofs = np.array([
    0, 1, 2,  # Fix node 0 (at origin) in x, y, z
    7,        # Fix node 2 (at 0,1,0) in y
    11,       # Fix node 3 (at 0,0,1) in z
])

# Use scikit-fem's tools to correctly modify the system for BCs
# This is far more robust than the manual method.
K_condensed, F_condensed = skfem.condense(K, F, D=fixed_dofs)[:2]

# 6. Solve for Displacements
u_condensed = spsolve(K_condensed, F_condensed)
# Reconstruct the full displacement vector
u = skfem.condense(K, F, x=u_condensed, D=fixed_dofs)[2]

print("Displacements (U):\n", u.reshape(-1, 3))

# 7. Post-process for Stress
# We can evaluate the stress at the center of our single element
# For linear elements, stress is constant throughout the element.
element_midpoint = mesh.p.mean(axis=1, keepdims=True)

# Interpolate the displacement solution and get its gradient at the midpoint
u_interpolated = basis.interpolate(u)
grad_u = u_interpolated.grad(element_midpoint)

# Calculate strain and stress tensors
strain_tensor = 0.5 * (grad_u[0] + grad_u[0].T)
stress_tensor = stress(strain_tensor)

# Convert stress tensor to Voigt notation [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy]
stress_voigt = np.array([
    stress_tensor[0, 0], stress_tensor[1, 1], stress_tensor[2, 2],
    stress_tensor[1, 2], stress_tensor[0, 2], stress_tensor[0, 1],
])

print("\nStresses (Voigt notation) in the element:\n", stress_voigt)
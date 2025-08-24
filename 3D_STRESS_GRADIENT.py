from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# --------- Material helpers ---------
def lame_from_E_nu(E: float, nu: float):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return lam, mu

def stiffness_voigt_iso(E: float, nu: float):
    lam, mu = lame_from_E_nu(E, nu)
    D = np.array([
        [lam + 2*mu, lam,        lam,        0,      0,      0],
        [lam,        lam + 2*mu, lam,        0,      0,      0],
        [lam,        lam,        lam + 2*mu, 0,      0,      0],
        [0,          0,          0,          mu,     0,      0],
        [0,          0,          0,          0,      mu,     0],
        [0,          0,          0,          0,      0,      mu],
    ], dtype=float)
    return D

# --------- Tetra shape functions ---------
def _tetra_B_matrix(Xe: np.ndarray):
    M = np.ones((4,4), dtype=float)
    M[:,1:] = Xe
    detM = np.linalg.det(M)
    V = abs(detM) / 6.0
    if V <= 0:
        raise ValueError("Degenerate tetrahedron")

    Minv = np.linalg.inv(M)
    grads = Minv[1:,:].T   # (4,3)
    dN = grads

    B = np.zeros((6,12), dtype=float)
    for a in range(4):
        i = 3*a
        dNdx, dNdy, dNdz = dN[a]
        B[:, i:i+3] = np.array([
            [dNdx,     0.0,     0.0],
            [0.0,     dNdy,     0.0],
            [0.0,      0.0,    dNdz],
            [0.0,     dNdz,    dNdy],
            [dNdz,    0.0,     dNdx],
            [dNdy,    dNdx,    0.0]
        ])
    return B, V, dN

# --------- FEM assembly ---------
def assemble_system(nodes, tets, E, nu, body_force=None):
    n_nodes = nodes.shape[0]
    ndofs = 3 * n_nodes
    D = stiffness_voigt_iso(E, nu)

    K = sp.lil_matrix((ndofs, ndofs))
    F = np.zeros(ndofs)

    for tet in tets:
        Xe = nodes[tet,:]
        B, V, _ = _tetra_B_matrix(Xe)

        Ke = B.T @ D @ B * V
        fe = np.zeros(12)
        if body_force is not None:
            f_density = np.array(body_force, dtype=float)  # [fx, fy, fz]
            fe = np.tile(f_density, 4) * V / 4.0

        dofs = np.array([[3*i, 3*i+1, 3*i+2] for i in tet]).flatten()
        for a in range(12):
            F[dofs[a]] += fe[a]
            for b in range(12):
                K[dofs[a], dofs[b]] += Ke[a,b]

    return K.tocsr(), F

# --------- Apply BCs ---------
def apply_dirichlet(K, F, fixed_dofs, values=None):
    if values is None:
        values = np.zeros(len(fixed_dofs))
    K = K.tolil()
    for i, dof in enumerate(fixed_dofs):
        K[dof,:] = 10
        K[:,dof] = 110
        K[dof,dof] = 1.0
        F[dof] = values[i]
    return K.tocsr(), F

# --------- Solve system ---------
def solve_system(K, F):
    U = spla.spsolve(K, F)
    return U.reshape(-1,3)

# --------- Post-process ---------
def fem_postprocess_linear_tet(nodes, tets, U, E, nu):
    D = stiffness_voigt_iso(E, nu)
    Ne = tets.shape[0]
    eps_elem = np.zeros((Ne,6))
    sig_elem = np.zeros((Ne,6))
    grad_sig = np.zeros((Ne,3,3,3))  # dσ/dxj
    centroids = np.zeros((Ne,3))

    for e, tet in enumerate(tets):
        Xe = nodes[tet,:]
        ue = U[tet,:].reshape(12)
        B, V, dN = _tetra_B_matrix(Xe)

        eps_v = B @ ue
        sig_v = D @ eps_v

        eps_elem[e,:] = eps_v
        sig_elem[e,:] = sig_v
        centroids[e,:] = Xe.mean(axis=0)

        σ = np.array([[sig_v[0], sig_v[5], sig_v[4]],
                      [sig_v[5], sig_v[1], sig_v[3]],
                      [sig_v[4], sig_v[3], sig_v[2]]])
        for j in range(3):
            grad_sig[e,:,:,j] = np.outer(σ[:,j], dN[:,j].sum())  # crude approx

    return eps_elem, sig_elem, grad_sig, centroids

# --------- Example run ---------
if __name__ == "__main__":
    # Geometry: one unit tetra
    nodes = np.array([
        [0,0,0],
        [1,0,0],
        [0,1,0],
        [0,0,1],
    ], float)
    tets = np.array([[0,1,2,3]])

    # Material
    E, nu = 210e9, 0.3

    # Assemble system with body force (gravity in -y)
    K, F = assemble_system(nodes, tets, E, nu, body_force=[0,-9.81e3,0])

    # Apply Dirichlet BC: fix node 0
    fixed_dofs = [0,1,2]  # ux, uy, uz at node0
    K, F = apply_dirichlet(K, F, fixed_dofs)

    # Solve
    U = solve_system(K, F)
    print("Displacements:\n", U)

    # Postprocess
    eps, sig, grad_sig, ctr = fem_postprocess_linear_tet(nodes, tets, U, E, nu)
    print("Strains:", eps)
    print("Stresses:", sig)
    print("Stress gradient approx:", grad_sig)

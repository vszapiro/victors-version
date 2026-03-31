"""Element stiffness matrices, coordinate transformation, and global assembly."""

import numpy as np


def build_rotation_matrix(d_hat):
    """Build the 3x3 rotation matrix from local to global coordinates.

    Local x-axis = element direction (d_hat).
    Local y and z are perpendicular, using reference vector approach.
    """
    local_x = d_hat.copy()

    # Choose reference vector not parallel to element direction
    ref = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(local_x, ref)) > 0.99:
        ref = np.array([1.0, 0.0, 0.0])

    local_z = np.cross(local_x, ref)
    local_z /= np.linalg.norm(local_z)

    local_y = np.cross(local_z, local_x)
    local_y /= np.linalg.norm(local_y)

    # R columns = local axes expressed in global coords
    R = np.column_stack([local_x, local_y, local_z])
    return R


def build_transformation_matrix(R):
    """Build the 12x12 block-diagonal transformation matrix from the 3x3 rotation."""
    Gamma = np.zeros((12, 12))
    for i in range(4):
        Gamma[3 * i:3 * i + 3, 3 * i:3 * i + 3] = R
    return Gamma


def build_local_stiffness(L, E, A, I, J, G, k_f=1.0, phi=0.0):
    """Build the 12x12 local stiffness matrix for a beam element.

    phi=0.0 gives Euler-Bernoulli; phi>0.0 applies Timoshenko shear flexibility.
    phi = 12*EI_eff / (G*A_s*L^2), where EI_eff = E*I/k_f.

    For ELBOW elements, k_f > 1.0 reduces bending and torsional stiffness.
    """
    EI = E * I / k_f
    GJ = G * J / k_f
    EA = E * A  # axial stiffness NOT modified by k_f

    k = np.zeros((12, 12))

    # Axial: DOFs 0 (u_i) and 6 (u_j)
    axial = EA / L
    k[0, 0] = axial
    k[0, 6] = -axial
    k[6, 0] = -axial
    k[6, 6] = axial

    # Torsion: DOFs 3 (theta_x_i) and 9 (theta_x_j)
    torsion = GJ / L
    k[3, 3] = torsion
    k[3, 9] = -torsion
    k[9, 3] = -torsion
    k[9, 9] = torsion

    # Bending in local x-y plane: DOFs 1 (v_i), 5 (theta_z_i), 7 (v_j), 11 (theta_z_j)
    L2 = L * L
    L3 = L2 * L
    c = EI / ((1.0 + phi) * L3)

    k[1, 1]  =  12.0 * c
    k[1, 5]  =   6.0 * L * c
    k[1, 7]  = -12.0 * c
    k[1, 11] =   6.0 * L * c

    k[5, 1]  =   6.0 * L * c
    k[5, 5]  =  (4.0 + phi) * L2 * c
    k[5, 7]  =  -6.0 * L * c
    k[5, 11] =  (2.0 - phi) * L2 * c

    k[7, 1]  = -12.0 * c
    k[7, 5]  =  -6.0 * L * c
    k[7, 7]  =  12.0 * c
    k[7, 11] =  -6.0 * L * c

    k[11, 1]  =   6.0 * L * c
    k[11, 5]  =  (2.0 - phi) * L2 * c
    k[11, 7]  =  -6.0 * L * c
    k[11, 11] =  (4.0 + phi) * L2 * c

    # Bending in local x-z plane: DOFs 2 (w_i), 4 (theta_y_i), 8 (w_j), 10 (theta_y_j)
    # Sign convention: for z-bending, the coupling between w and theta_y has opposite sign
    k[2, 2]  =  12.0 * c
    k[2, 4]  =  -6.0 * L * c
    k[2, 8]  = -12.0 * c
    k[2, 10] =  -6.0 * L * c

    k[4, 2]  =  -6.0 * L * c
    k[4, 4]  =  (4.0 + phi) * L2 * c
    k[4, 8]  =   6.0 * L * c
    k[4, 10] =  (2.0 - phi) * L2 * c

    k[8, 2]  = -12.0 * c
    k[8, 4]  =   6.0 * L * c
    k[8, 8]  =  12.0 * c
    k[8, 10] =   6.0 * L * c

    k[10, 2]  =  -6.0 * L * c
    k[10, 4]  =  (2.0 - phi) * L2 * c
    k[10, 8]  =   6.0 * L * c
    k[10, 10] =  (4.0 + phi) * L2 * c

    return k


def assemble_global_stiffness(elements, n_nodes, section, pipe_material, k_f_map,
                               use_timoshenko=False, A_s=None):
    """Assemble the global stiffness matrix.

    Args:
        elements: list of element dicts
        n_nodes: total number of nodes
        section: dict with A, I, J (cross-section properties)
        pipe_material: dict with elastic_modulus_MPa, shear_modulus_MPa
        k_f_map: dict mapping element index -> flexibility factor (1.0 for straight)
        use_timoshenko: if True, apply Timoshenko shear flexibility (phi > 0)
        A_s: effective shear area (mm^2); required if use_timoshenko=True

    Returns:
        K_global: (6*n_nodes, 6*n_nodes) global stiffness matrix
        gamma_list: list of 12x12 transformation matrices per element
        k_local_list: list of 12x12 local stiffness matrices per element
    """
    n_dof = 6 * n_nodes
    K = np.zeros((n_dof, n_dof))

    E = pipe_material["elastic_modulus_MPa"]
    G = pipe_material["shear_modulus_MPa"]
    A = section["A"]
    I = section["I"]
    J = section["J"]

    gamma_list = []
    k_local_list = []

    for idx, elem in enumerate(elements):
        L = elem["length"]
        d_hat = elem["d_hat"]
        k_f = k_f_map.get(idx, 1.0)

        # Timoshenko shear parameter Phi = 12*EI_eff / (G*A_s*L^2)
        phi = 0.0
        if use_timoshenko and A_s is not None and A_s > 0:
            EI_eff = E * I / k_f
            phi = 12.0 * EI_eff / (G * A_s * L * L)

        R = build_rotation_matrix(d_hat)
        Gamma = build_transformation_matrix(R)
        k_local = build_local_stiffness(L, E, A, I, J, G, k_f, phi)

        gamma_list.append(Gamma)
        k_local_list.append(k_local)

        # Transform to global
        k_global = Gamma.T @ k_local @ Gamma

        # Scatter into global matrix
        ni = elem["node_i"]
        nj = elem["node_j"]
        dofs = list(range(6 * ni, 6 * ni + 6)) + list(range(6 * nj, 6 * nj + 6))

        for a in range(12):
            for b in range(12):
                K[dofs[a], dofs[b]] += k_global[a, b]

    return K, gamma_list, k_local_list

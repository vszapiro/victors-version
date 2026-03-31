"""System partitioning, solve, reaction forces, and internal element forces."""

import numpy as np
import sys


def solve_system(K, F_ext, u_rpv, u_cnv, n_nodes):
    """Solve the partitioned system for unknown displacements.

    Prescribed DOFs: all 6 at node 0 (RPV) and all 6 at last node (CNV).
    Free DOFs: all interior nodes.

    Returns:
        u_all: full displacement vector (6*n_nodes,)
        F_reactions: reaction force vector (6*n_nodes,)
    """
    n_dof = 6 * n_nodes
    last_node = n_nodes - 1

    # Prescribed DOF indices
    prescribed = list(range(0, 6)) + list(range(6 * last_node, 6 * last_node + 6))
    free = [i for i in range(n_dof) if i not in prescribed]

    # Build prescribed displacement vector
    u_p = np.zeros(len(prescribed))
    u_p[:6] = u_rpv
    u_p[6:] = u_cnv

    # Assemble full displacement vector
    u_all = np.zeros(n_dof)
    for i, idx in enumerate(prescribed):
        u_all[idx] = u_p[i]

    if len(free) > 0:
        # Extract sub-matrices
        pf = np.ix_(free, free)
        pp = np.ix_(free, prescribed)

        K_ff = K[pf]
        K_fp = K[pp]

        F_f = F_ext[free]

        # Check conditioning
        cond = np.linalg.cond(K_ff)
        if cond > 1e12:
            print("WARNING: Stiffness matrix is ill-conditioned (condition number = {:.2e})".format(cond),
                  file=sys.stderr)

        # Solve: K_ff * u_f = F_f - K_fp * u_p
        rhs = F_f - K_fp @ u_p
        u_f = np.linalg.solve(K_ff, rhs)

        for i, idx in enumerate(free):
            u_all[idx] = u_f[i]

    # Reaction forces
    F_reactions = K @ u_all - F_ext

    return u_all, F_reactions


def compute_element_forces(elements, gamma_list, k_local_list, u_all,
                            thermal=False, pipe_mat=None, section=None, ops=None):
    """Compute internal forces/moments for each element in local coordinates.

    For the thermal load case (thermal=True), subtracts the thermal pre-strain
    contribution from recovered element forces (ENL subtraction).

    Returns:
        elem_forces: list of 12-component local force vectors per element
    """
    if thermal:
        E     = pipe_mat["elastic_modulus_MPa"]
        A     = section["A"]
        alpha = pipe_mat["CTE_per_C"]
        dT    = ops["fluid_temperature_C"] - ops["ambient_temperature_C"]
        F_th  = E * A * alpha * dT

    elem_forces = []

    for idx, elem in enumerate(elements):
        ni = elem["node_i"]
        nj = elem["node_j"]

        # Extract element global displacements
        u_elem_global = np.zeros(12)
        u_elem_global[:6] = u_all[6 * ni:6 * ni + 6]
        u_elem_global[6:] = u_all[6 * nj:6 * nj + 6]

        # Transform to local
        Gamma = gamma_list[idx]
        u_elem_local = Gamma @ u_elem_global

        # Local internal forces
        f_local = k_local_list[idx] @ u_elem_local

        # ENL subtraction — only for thermal load case
        if thermal:
            f_th_local    = np.zeros(12)
            f_th_local[0] = -F_th   # axial compression at node i
            f_th_local[6] = +F_th   # axial tension at node j
            f_local       = f_local - f_th_local

        elem_forces.append(f_local)

    return elem_forces


def compute_node_moments(elements, elem_forces, n_nodes):
    """Compute the worst-case resultant bending moment at each node.

    At each node, take the maximum resultant moment from all element ends
    connected to that node.

    Returns:
        node_moments: array of resultant moments (n_nodes,)
    """
    node_moments = np.zeros(n_nodes)

    for idx, elem in enumerate(elements):
        f = elem_forces[idx]

        # Node i end: moments are f[3], f[4], f[5] (Mx, My, Mz)
        M_i = np.sqrt(f[3]**2 + f[4]**2 + f[5]**2)

        # Node j end: moments are f[9], f[10], f[11]
        M_j = np.sqrt(f[9]**2 + f[10]**2 + f[11]**2)

        ni = elem["node_i"]
        nj = elem["node_j"]

        node_moments[ni] = max(node_moments[ni], M_i)
        node_moments[nj] = max(node_moments[nj], M_j)

    return node_moments

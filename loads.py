"""Thermal displacement calculation, thermal force vector, and deadweight loads."""

import numpy as np


def compute_thermal_displacements(coords, rpv, cnv, operating_conditions,
                                   rpv_fix_y_mm=200.0):
    """Compute prescribed thermal displacements at the RPV and CNV anchor nodes.

    Pipe node coordinates (coords) remain in the global coordinate system.
    Each vessel expands from its own fixed support point, also in global
    coordinates. The prescribed displacement at each nozzle is therefore:
        u = alpha * dT * (nozzle_global - vessel_fixed_point_global)

    Fixed support points (global):
        RPV: [0.0, rpv_fix_y_mm, 0.0]  — vessel support ring elevation
        CNV: [0.0, 0.0, 0.0]            — containment fixed at global origin

    Returns:
        u_rpv: 6-component displacement vector for node 0
        u_cnv: 6-component displacement vector for last node
    """
    T_ambient = operating_conditions["ambient_temperature_C"]

    # Vessel fixed support points in global coordinates
    rpv_fixed_point = np.array([0.0, rpv_fix_y_mm, 0.0])
    cnv_fixed_point = np.array([0.0, 0.0, 0.0])

    # RPV anchor (node 0): displacement relative to RPV fixed support
    nozzle_rpv = np.array(coords[0], dtype=float)
    dT_rpv = rpv["operating_temperature_C"] - T_ambient
    alpha_rpv = rpv["material"]["CTE_per_C"]
    rel_rpv = nozzle_rpv - rpv_fixed_point
    disp_rpv = alpha_rpv * dT_rpv * rel_rpv
    u_rpv = np.array([disp_rpv[0], disp_rpv[1], disp_rpv[2], 0.0, 0.0, 0.0])

    # CNV anchor (last node): displacement relative to CNV fixed support
    nozzle_cnv = np.array(coords[-1], dtype=float)
    dT_cnv = cnv["operating_temperature_C"] - T_ambient
    alpha_cnv = cnv["material"]["CTE_per_C"]
    rel_cnv = nozzle_cnv - cnv_fixed_point
    disp_cnv = alpha_cnv * dT_cnv * rel_cnv
    u_cnv = np.array([disp_cnv[0], disp_cnv[1], disp_cnv[2], 0.0, 0.0, 0.0])

    return u_rpv, u_cnv


def compute_thermal_forces(elements, gamma_list, pipe_material, section,
                           operating_conditions):
    """Compute equivalent nodal forces from pipe self-thermal elongation.

    Returns:
        F_thermal: global force vector (6*n_nodes,)
    """
    n_nodes = max(e["node_j"] for e in elements) + 1
    n_dof = 6 * n_nodes
    F = np.zeros(n_dof)

    E = pipe_material["elastic_modulus_MPa"]
    A = section["A"]
    alpha = pipe_material["CTE_per_C"]
    dT = operating_conditions["fluid_temperature_C"] - operating_conditions["ambient_temperature_C"]
    F_th = E * A * alpha * dT

    for idx, elem in enumerate(elements):
        # Local thermal force: compression at node i, tension at node j (along local x)
        f_local = np.zeros(12)
        f_local[0] = -F_th
        f_local[6] = F_th

        # Transform to global
        Gamma = gamma_list[idx]
        f_global = Gamma.T @ f_local

        # Assemble
        ni = elem["node_i"]
        nj = elem["node_j"]
        dofs_i = slice(6 * ni, 6 * ni + 6)
        dofs_j = slice(6 * nj, 6 * nj + 6)
        F[dofs_i] += f_global[:6]
        F[dofs_j] += f_global[6:]

    return F


def compute_gravity_forces(elements, section, pipe_material, fluid, n_nodes):
    """Compute lumped gravity nodal forces.

    Returns:
        F_gravity: global force vector (6*n_nodes,)
    """
    n_dof = 6 * n_nodes
    F = np.zeros(n_dof)

    ID_mm = section["ID"]
    A_metal_m2 = section["A"] / 1e6  # mm^2 -> m^2
    A_fluid_m2 = (np.pi / 4.0) * (ID_mm / 1000.0) ** 2  # m^2

    rho_pipe = pipe_material["density_kg_per_m3"]
    rho_fluid = fluid["density_kg_per_m3"]

    w_total = rho_pipe * A_metal_m2 + rho_fluid * A_fluid_m2  # kg/m
    g = 9.80665  # m/s^2
    q = w_total * g / 1000.0  # N/mm

    for elem in elements:
        L = elem["length"]
        W_half = q * L / 2.0  # N

        ni = elem["node_i"]
        nj = elem["node_j"]

        # Global Y DOF index: 6*node + 1
        F[6 * ni + 1] -= W_half
        F[6 * nj + 1] -= W_half

    return F

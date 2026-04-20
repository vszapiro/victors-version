"""ASME NB-3652 Equations 9 and 10 stress compliance check."""

import numpy as np
from .materials import get_stress_indices_straight, get_stress_indices_elbow


def evaluate_stresses(elements, M_sustained, M_thermal, node_types, section,
                      pipe_material, rpv, cnv, operating_conditions,
                      elbow_h, n_nodes):
    """Evaluate NB-3652 Eq. 9 and Eq. 10 at every node.

    M_sustained: moments from gravity only (sustained load case) -> used in Eq. 9
    M_thermal:   moments from thermal expansion only             -> used in Eq. 10

    Returns:
        results: list of dicts per node with stress values, allowables, and status.
    """
    P = operating_conditions["design_pressure_MPa"]
    Do = section["OD"]
    t = Do - section["ID"]  # wall thickness
    t = t / 2.0  # half the difference = wall thickness
    # Recalculate: t = wall_thickness = (OD - ID) / 2
    I = section["I"]
    r_m = section["r_m"]
    R_elbow = (elbow_h * r_m ** 2 / t) if elbow_h is not None else None

    Sm_pipe = pipe_material["Sm_MPa"]
    Sm_rpv = rpv["material"]["Sm_MPa"]
    Sm_cnv = cnv["material"]["Sm_MPa"]

    # Material properties for C3 term at anchors
    E_pipe = pipe_material["elastic_modulus_MPa"]
    alpha_pipe = pipe_material["CTE_per_C"]
    T_pipe = operating_conditions["fluid_temperature_C"]

    E_rpv = rpv["material"]["elastic_modulus_MPa"]
    alpha_rpv = rpv["material"]["CTE_per_C"]
    T_rpv = rpv["operating_temperature_C"]

    E_cnv = cnv["material"]["elastic_modulus_MPa"]
    alpha_cnv = cnv["material"]["CTE_per_C"]
    T_cnv = cnv["operating_temperature_C"]

    results = []

    # Build a map: for each node, what element types are connected to it
    node_elem_types = [set() for _ in range(n_nodes)]
    for elem in elements:
        node_elem_types[elem["node_i"]].add(elem["elem_type"])
        node_elem_types[elem["node_j"]].add(elem["elem_type"])

    for k in range(n_nodes):
        M_s = M_sustained[k]
        M_t = M_thermal[k]
        ntype = node_types[k]

        # Determine Sm — NB-3651.4: at a dissimilar-material junction use the lesser Sm
        if k == 0:
            Sm = min(Sm_pipe, Sm_rpv)
        elif k == n_nodes - 1:
            Sm = min(Sm_pipe, Sm_cnv)
        else:
            Sm = Sm_pipe

        # Determine stress indices based on connected element types
        if "ELBOW" in node_elem_types[k] and elbow_h is not None:
            indices = get_stress_indices_elbow(elbow_h, R_elbow, r_m)
        else:
            indices = get_stress_indices_straight()

        B1 = indices["B1"]
        B2 = indices["B2"]
        C1 = indices["C1"]
        C2 = indices["C2"]

        # Pressure term
        pressure_term = P * Do / (2.0 * t)

        # Separate moment terms per load case
        moment_term_eq9  = Do * abs(M_s) / (2.0 * I)   # sustained (gravity)
        moment_term_eq10 = Do * abs(M_t) / (2.0 * I)   # thermal expansion

        # Equation 9: Primary stress (sustained loads only)
        S_eq9 = B1 * pressure_term + B2 * moment_term_eq9
        allowable_eq9 = 1.5 * Sm

        # Equation 10: Secondary stress (thermal expansion only)
        S_eq10 = C1 * pressure_term + C2 * moment_term_eq10

        # C3 thermal discontinuity term at anchor nodes (NB-3653.1).
        # T_a = pipe metal temperature (side a), T_b = vessel metal temperature (side b).
        C3_term = 0.0
        if k == 0:
            C3 = 0.6
            E_ab = (E_pipe + E_rpv) / 2.0
            C3_term = C3 * E_ab * abs(alpha_pipe * T_pipe - alpha_rpv * T_rpv)
            S_eq10 += C3_term
        elif k == n_nodes - 1:
            C3 = 0.6
            E_ab = (E_pipe + E_cnv) / 2.0
            C3_term = C3 * E_ab * abs(alpha_pipe * T_pipe - alpha_cnv * T_cnv)
            S_eq10 += C3_term

        allowable_eq10 = 3.0 * Sm

        # Utilization
        util_eq9 = (S_eq9 / allowable_eq9) * 100.0 if allowable_eq9 > 0 else float('inf')
        util_eq10 = (S_eq10 / allowable_eq10) * 100.0 if allowable_eq10 > 0 else float('inf')

        pass_eq9 = S_eq9 <= allowable_eq9
        pass_eq10 = S_eq10 <= allowable_eq10
        status = "PASS" if (pass_eq9 and pass_eq10) else "FAIL"

        results.append({
            "node": k,
            "type": ntype,
            "Sm": Sm,
            "B1": B1, "B2": B2, "C1": C1, "C2": C2,
            "S_eq9": S_eq9,
            "allowable_eq9": allowable_eq9,
            "util_eq9": util_eq9,
            "pass_eq9": pass_eq9,
            "S_eq10": S_eq10,
            "allowable_eq10": allowable_eq10,
            "util_eq10": util_eq10,
            "pass_eq10": pass_eq10,
            "C3_term": C3_term,
            "status": status,
            "moment_sustained": M_s,
            "moment_thermal": M_t,
        })

    return results


def determine_overall_result(results):
    """Determine overall pass/fail and governing node/equation.

    Returns:
        overall_pass: bool
        governing: dict with details of the governing stress check
        failures: list of dicts for nodes that fail
    """
    overall_pass = all(r["status"] == "PASS" for r in results)

    # Find governing (highest utilization across both equations)
    max_util = 0.0
    governing = None

    for r in results:
        if r["util_eq9"] > max_util:
            max_util = r["util_eq9"]
            governing = {
                "node": r["node"],
                "equation": 9,
                "stress": r["S_eq9"],
                "allowable": r["allowable_eq9"],
                "utilization": r["util_eq9"],
            }
        if r["util_eq10"] > max_util:
            max_util = r["util_eq10"]
            governing = {
                "node": r["node"],
                "equation": 10,
                "stress": r["S_eq10"],
                "allowable": r["allowable_eq10"],
                "utilization": r["util_eq10"],
            }

    if governing is not None:
        governing["margin"] = 100.0 - governing["utilization"]

    # Collect failures
    failures = []
    for r in results:
        if not r["pass_eq9"]:
            failures.append({
                "node": r["node"],
                "equation": 9,
                "stress": r["S_eq9"],
                "allowable": r["allowable_eq9"],
                "over_by": (r["S_eq9"] / r["allowable_eq9"] - 1.0) * 100.0,
            })
        if not r["pass_eq10"]:
            failures.append({
                "node": r["node"],
                "equation": 10,
                "stress": r["S_eq10"],
                "allowable": r["allowable_eq10"],
                "over_by": (r["S_eq10"] / r["allowable_eq10"] - 1.0) * 100.0,
            })

    return overall_pass, governing, failures

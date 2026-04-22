#!/usr/bin/env python3
"""Pipe Stress Scoping Tool — ASME NB-3652 Check.

Entry point: reads a JSON input file, runs the Direct Stiffness Method analysis,
and reports pass/fail per ASME Section III NB-3652 Equations 9 and 10.

Usage:
    python -m pipe_stress_checker.main input.json [--json]
"""

import sys
import json
import os
import numpy as np

from .geometry import validate_coordinates, compute_elements, expand_bends, get_node_types
from .materials import (
    compute_pipe_section_properties,
    compute_elbow_flexibility,
    compute_shear_area,
)
from .stiffness import assemble_global_stiffness
from .loads import compute_thermal_displacements, compute_thermal_forces, compute_gravity_forces
from .solver import solve_system, compute_element_forces, compute_node_moments
from .stress_check import evaluate_stresses, determine_overall_result
from .output import print_report, write_json_output


def validate_input(data):
    """Validate required fields and value ranges in the input data."""
    required_top = ["pipe", "rpv", "cnv", "operating_conditions", "fluid"]
    for key in required_top:
        if key not in data:
            raise ValueError("Missing required top-level key: '{}'".format(key))

    pipe = data["pipe"]
    if "coordinates_mm" not in pipe:
        raise ValueError("Missing 'pipe.coordinates_mm'.")
    if "inner_diameter_mm" not in pipe:
        raise ValueError("Missing 'pipe.inner_diameter_mm'.")
    if "wall_thickness_mm" not in pipe:
        raise ValueError("Missing 'pipe.wall_thickness_mm'.")
    if "material" not in pipe:
        raise ValueError("Missing 'pipe.material'.")

    mat = pipe["material"]
    for key in ["elastic_modulus_MPa", "shear_modulus_MPa", "poisson_ratio",
                "yield_strength_MPa", "ultimate_strength_MPa", "CTE_per_C",
                "Sm_MPa", "density_kg_per_m3"]:
        if key not in mat:
            raise ValueError("Missing 'pipe.material.{}'.".format(key))

    # Positive value checks
    for key in ["inner_diameter_mm", "wall_thickness_mm"]:
        if pipe[key] <= 0:
            raise ValueError("'pipe.{}' must be positive.".format(key))

    for key in ["elastic_modulus_MPa", "shear_modulus_MPa", "yield_strength_MPa",
                "ultimate_strength_MPa", "Sm_MPa", "density_kg_per_m3"]:
        if mat[key] <= 0:
            raise ValueError("'pipe.material.{}' must be positive.".format(key))

    if mat["CTE_per_C"] <= 0:
        raise ValueError("'pipe.material.CTE_per_C' must be positive.")

    ops = data["operating_conditions"]
    for key in ["design_pressure_MPa", "fluid_temperature_C", "ambient_temperature_C"]:
        if key not in ops:
            raise ValueError("Missing 'operating_conditions.{}'.".format(key))

    if ops["design_pressure_MPa"] < 0:
        raise ValueError("'operating_conditions.design_pressure_MPa' must be non-negative.")

    for vessel_key in ["rpv", "cnv"]:
        v = data[vessel_key]
        for key in ["operating_temperature_C", "material"]:
            if key not in v:
                raise ValueError("Missing '{}.{}'.".format(vessel_key, key))
        vm = v["material"]
        for key in ["elastic_modulus_MPa", "poisson_ratio", "CTE_per_C", "Sm_MPa"]:
            if key not in vm:
                raise ValueError("Missing '{}.material.{}'.".format(vessel_key, key))
        if vm["Sm_MPa"] <= 0:
            raise ValueError("'{}.material.Sm_MPa' must be positive.".format(vessel_key))

    if "density_kg_per_m3" not in data["fluid"]:
        raise ValueError("Missing 'fluid.density_kg_per_m3'.")


def _print_timoshenko_comparison(stress_results, M_sustained, M_thermal_ts,
                                  elements, node_types, section,
                                  pipe_mat, rpv, cnv, ops, elbow_h, n_nodes, A_s):
    """Print a side-by-side comparison of Euler-Bernoulli vs Timoshenko for Eq. 10."""
    # Evaluate stresses with Timoshenko thermal moments (Eq.9 moments unchanged — gravity only)
    ts_stress_results = evaluate_stresses(
        elements, M_sustained, M_thermal_ts, node_types, section,
        pipe_mat, rpv, cnv, ops, elbow_h, n_nodes
    )

    print()
    print("--- Timoshenko vs Euler-Bernoulli: Eq. 10 (Thermal Expansion) ---")
    print("    Effective shear area A_s = {:.2f} mm^2".format(A_s))
    hdr = "{:>4s}  {:>6s}  {:>12s}  {:>9s}  {:>12s}  {:>9s}  {:>8s}".format(
        "Node", "Type", "M_th_EB(Nmm)", "Eq10_EB%", "M_th_TS(Nmm)", "Eq10_TS%", "Diff%")
    print(hdr)
    print("-" * len(hdr))

    for r_eb, r_ts in zip(stress_results, ts_stress_results):
        M_eb = r_eb["moment_thermal"]
        M_ts = r_ts["moment_thermal"]
        u_eb = r_eb["util_eq10"]
        u_ts = r_ts["util_eq10"]
        diff = u_ts - u_eb
        print("{:4d}  {:>6s}  {:12.1f}  {:8.1f}%  {:12.1f}  {:8.1f}%  {:+8.1f}%".format(
            r_eb["node"], r_eb["type"], M_eb, u_eb, M_ts, u_ts, diff))
    print()


def run_analysis(input_path, write_json=False):
    """Run the full pipe stress analysis pipeline."""
    # Load input
    with open(input_path, "r") as f:
        data = json.load(f)

    validate_input(data)

    pipe = data["pipe"]
    rpv = data["rpv"]
    cnv = data["cnv"]
    ops = data["operating_conditions"]
    fluid = data["fluid"]
    pipe_mat = pipe["material"]

    coords = np.array(pipe["coordinates_mm"], dtype=float)
    validate_coordinates(coords)

    # Expand virtual corner points into explicit arc elements.
    # Each direction-change node is replaced by trimmed straight runs + a
    # discretised quarter-circle arc; only the arc elements are marked ELBOW.
    bend_radius = pipe.get("bend_radius_mm")
    k_f_value = None
    elbow_h = None
    k_f_map = {}

    if bend_radius is not None and bend_radius > 0:
        coords, elbow_elem_indices, t_in_indices, t_out_indices = expand_bends(coords, bend_radius)
        tangent_point_indices = t_in_indices | t_out_indices
    else:
        elbow_elem_indices = set()
        t_in_indices = set()
        t_out_indices = set()
        tangent_point_indices = set()

    n_nodes = len(coords)
    elements = compute_elements(coords)

    # Mark arc elements as ELBOW; all others remain PIPE
    for idx in elbow_elem_indices:
        elements[idx]["elem_type"] = "ELBOW"

    # Collect nodes adjacent to ELBOW elements, then remove tangent points.
    # Tangent points (EL-IN / EL-OUT) border arc elements but lie on the straight
    # run — they use straight-pipe stress indices, not elbow indices.
    elbow_nodes = set()
    for elem in elements:
        if elem["elem_type"] == "ELBOW":
            elbow_nodes.add(elem["node_i"])
            elbow_nodes.add(elem["node_j"])
    elbow_nodes -= tangent_point_indices
    elbow_nodes.discard(0)
    elbow_nodes.discard(n_nodes - 1)

    node_types = get_node_types(elements, n_nodes, elbow_nodes, t_in_indices, t_out_indices)

    # Section properties
    section = compute_pipe_section_properties(pipe["inner_diameter_mm"], pipe["wall_thickness_mm"])

    # Elbow flexibility — applied to all ELBOW-typed elements
    if bend_radius is not None and bend_radius > 0 and len(elbow_nodes) > 0:
        k_f_value, elbow_h = compute_elbow_flexibility(
            pipe["wall_thickness_mm"], bend_radius, section["r_m"],
            ops["design_pressure_MPa"], pipe_mat["elastic_modulus_MPa"]
        )
        for idx, elem in enumerate(elements):
            if elem["elem_type"] == "ELBOW":
                k_f_map[idx] = k_f_value

    # Shear area for Timoshenko theory
    A_s = compute_shear_area(section)

    # Assemble global stiffness — Euler-Bernoulli (baseline)
    K, gamma_list, k_local_list = assemble_global_stiffness(
        elements, n_nodes, section, pipe_mat, k_f_map
    )

    # Assemble global stiffness — Timoshenko (parallel)
    K_ts, gamma_list_ts, k_local_list_ts = assemble_global_stiffness(
        elements, n_nodes, section, pipe_mat, k_f_map,
        use_timoshenko=True, A_s=A_s
    )

    # Compute loads
    rpv_fix_y_mm = 200.0  # RPV support ring elevation in global Y (mm)
    u_rpv, u_cnv = compute_thermal_displacements(coords, rpv, cnv, ops,
                                                  rpv_fix_y_mm=rpv_fix_y_mm)
    F_thermal = compute_thermal_forces(elements, gamma_list, pipe_mat, section, ops)
    F_gravity = compute_gravity_forces(elements, section, pipe_mat, fluid, n_nodes)

    # Load Case 1: Sustained (gravity only, zero anchor displacements) -> Eq. 9
    zero_rpv = np.zeros(6)
    zero_cnv = np.zeros(6)
    u_sustained, F_react_sustained = solve_system(K, F_gravity, zero_rpv, zero_cnv, n_nodes)
    elem_forces_sustained = compute_element_forces(elements, gamma_list, k_local_list, u_sustained)
    M_sustained = compute_node_moments(elements, elem_forces_sustained, n_nodes)

    # Load Case 2: Thermal expansion only (thermal forces + anchor displacements) -> Eq. 10
    # Euler-Bernoulli solution
    u_thermal, F_react_thermal = solve_system(K, F_thermal, u_rpv, u_cnv, n_nodes)
    elem_forces_thermal = compute_element_forces(
        elements, gamma_list, k_local_list, u_thermal,
        thermal=True, pipe_mat=pipe_mat, section=section, ops=ops)
    M_thermal = compute_node_moments(elements, elem_forces_thermal, n_nodes)

    # Timoshenko solution for Load Case 2
    u_thermal_ts, _ = solve_system(K_ts, F_thermal, u_rpv, u_cnv, n_nodes)
    elem_forces_thermal_ts = compute_element_forces(
        elements, gamma_list_ts, k_local_list_ts, u_thermal_ts,
        thermal=True, pipe_mat=pipe_mat, section=section, ops=ops)
    M_thermal_ts = compute_node_moments(elements, elem_forces_thermal_ts, n_nodes)

    # Total reactions = sum of both load cases (for reporting)
    F_reactions = F_react_sustained + F_react_thermal
    u_all = u_sustained + u_thermal

    # Stress check
    stress_results = evaluate_stresses(
        elements, M_sustained, M_thermal, node_types, section,
        pipe_mat, rpv, cnv, ops, elbow_h, n_nodes
    )
    overall_pass, governing, failures = determine_overall_result(stress_results)

    # Timoshenko comparison table for Eq. 10
    _print_timoshenko_comparison(
        stress_results, M_sustained, M_thermal_ts,
        elements, node_types, section,
        pipe_mat, rpv, cnv, ops, elbow_h, n_nodes, A_s
    )

    # Output
    print_report(
        input_path, pipe, rpv, cnv, ops, section, elements, elbow_nodes,
        k_f_value, elbow_h, u_rpv, u_cnv, stress_results, overall_pass,
        governing, failures, F_reactions, n_nodes, u_all
    )

    if write_json:
        base = os.path.splitext(input_path)[0]
        json_out = base + "_results.json"
        write_json_output(
            json_out, stress_results, overall_pass, governing, failures,
            u_rpv, u_cnv, F_reactions, u_all, n_nodes
        )

    return overall_pass


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m pipe_stress_checker.main <input.json> [--json]")
        sys.exit(1)

    input_path = sys.argv[1]
    write_json = "--json" in sys.argv

    if not os.path.isfile(input_path):
        print("ERROR: Input file '{}' not found.".format(input_path), file=sys.stderr)
        sys.exit(1)

    try:
        passed = run_analysis(input_path, write_json)
        sys.exit(0 if passed else 1)
    except Exception as e:
        print("ERROR: {}".format(e), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

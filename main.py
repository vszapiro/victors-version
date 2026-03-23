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

from .geometry import validate_coordinates, compute_elements, classify_elements, get_node_types
from .materials import (
    compute_pipe_section_properties,
    compute_elbow_flexibility,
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
    n_nodes = len(coords)

    # Geometry processing
    elements = compute_elements(coords)
    elements, elbow_nodes = classify_elements(elements, n_nodes)
    node_types = get_node_types(elements, n_nodes, elbow_nodes)

    # Section properties
    section = compute_pipe_section_properties(pipe["inner_diameter_mm"], pipe["wall_thickness_mm"])

    # Elbow flexibility
    bend_radius = pipe.get("bend_radius_mm")
    k_f_value = None
    elbow_h = None
    k_f_map = {}

    if bend_radius is not None and bend_radius > 0 and len(elbow_nodes) > 0:
        k_f_value, elbow_h = compute_elbow_flexibility(
            pipe["wall_thickness_mm"], bend_radius, section["r_m"],
            ops["design_pressure_MPa"], pipe_mat["elastic_modulus_MPa"]
        )
        for idx, elem in enumerate(elements):
            if elem["elem_type"] == "ELBOW":
                k_f_map[idx] = k_f_value

    # Assemble global stiffness
    K, gamma_list, k_local_list = assemble_global_stiffness(
        elements, n_nodes, section, pipe_mat, k_f_map
    )

    # Compute loads
    u_rpv, u_cnv = compute_thermal_displacements(coords, rpv, cnv, ops)
    F_thermal = compute_thermal_forces(elements, gamma_list, pipe_mat, section, ops)
    F_gravity = compute_gravity_forces(elements, section, pipe_mat, fluid, n_nodes)
    F_ext = F_thermal + F_gravity

    # Solve
    u_all, F_reactions = solve_system(K, F_ext, u_rpv, u_cnv, n_nodes)

    # Internal forces
    elem_forces = compute_element_forces(elements, gamma_list, k_local_list, u_all)
    node_moments = compute_node_moments(elements, elem_forces, n_nodes)

    # Stress check
    stress_results = evaluate_stresses(
        elements, node_moments, node_types, section,
        pipe_mat, rpv, cnv, ops, elbow_h, n_nodes
    )
    overall_pass, governing, failures = determine_overall_result(stress_results)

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

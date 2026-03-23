"""Report formatting and printing."""

import json
import numpy as np


def print_report(input_file, pipe_data, rpv, cnv, operating_conditions,
                 section, elements, elbow_nodes, k_f_value, elbow_h,
                 u_rpv, u_cnv, stress_results, overall_pass, governing,
                 failures, F_reactions, n_nodes, u_all):
    """Print the full structured text report to stdout."""

    mat = pipe_data["material"]
    OD = section["OD"]
    ID = section["ID"]
    t = (OD - ID) / 2.0

    n_elbows = len(elbow_nodes)

    print("=" * 56)
    print("  PIPE STRESS SCOPING TOOL — ASME NB-3652 CHECK")
    print("=" * 56)
    print("Input file: {}".format(input_file))
    print("Pipe material: {}".format(mat["name"]))
    print("Pipe OD: {:.2f} mm, WT: {:.2f} mm, ID: {:.2f} mm".format(OD, t, ID))
    print("Design pressure: {:.2f} MPa".format(operating_conditions["design_pressure_MPa"]))
    print("RPV temperature: {:.1f} °C, CNV temperature: {:.1f} °C".format(
        rpv["operating_temperature_C"], cnv["operating_temperature_C"]))
    print("Pipe temperature: {:.1f} °C, Ambient: {:.1f} °C".format(
        operating_conditions["fluid_temperature_C"],
        operating_conditions["ambient_temperature_C"]))
    print("Number of nodes: {}, Number of elements: {}".format(n_nodes, len(elements)))
    print("Number of elbows: {}".format(n_elbows))
    if k_f_value is not None:
        print("Elbow flexibility factor k_f: {:.3f}".format(k_f_value))
        print("Pipe-bend characteristic h: {:.4f}".format(elbow_h))
    else:
        print("Elbow flexibility factor k_f: N/A — sharp corners")

    # Thermal displacements
    print()
    print("--- Thermal Displacement Summary ---")
    print("RPV anchor displacement (mm): dX={:.4f}, dY={:.4f}, dZ={:.4f}".format(
        u_rpv[0], u_rpv[1], u_rpv[2]))
    print("CNV anchor displacement (mm): dX={:.4f}, dY={:.4f}, dZ={:.4f}".format(
        u_cnv[0], u_cnv[1], u_cnv[2]))
    net = u_cnv[:3] - u_rpv[:3]
    print("Net differential displacement (mm): dX={:.4f}, dY={:.4f}, dZ={:.4f}".format(
        net[0], net[1], net[2]))

    # Per-node stress table
    print()
    print("--- Per-Node Stress Check (ASME NB-3652) ---")
    hdr = "{:>4s}  {:>6s}  {:>8s}  {:>10s}  {:>8s}  {:>7s}  {:>11s}  {:>8s}  {:>7s}  {:>6s}".format(
        "Node", "Type", "S_m", "Eq9_stress", "1.5*Sm", "Eq9_%",
        "Eq10_stress", "3.0*Sm", "Eq10_%", "Status")
    print(hdr)
    print("-" * len(hdr))

    for r in stress_results:
        print("{:4d}  {:>6s}  {:8.2f}  {:10.2f}  {:8.2f}  {:6.1f}%  {:11.2f}  {:8.2f}  {:6.1f}%  {:>6s}".format(
            r["node"], r["type"], r["Sm"],
            r["S_eq9"], r["allowable_eq9"], r["util_eq9"],
            r["S_eq10"], r["allowable_eq10"], r["util_eq10"],
            r["status"]))

    # Governing result
    print()
    print("=" * 56)
    if overall_pass:
        print("  RESULT: PASS")
    else:
        print("  RESULT: FAIL")
    print("=" * 56)

    if governing:
        print("Governing node: {}".format(governing["node"]))
        print("Governing equation: Eq. {}".format(governing["equation"]))
        print("Governing stress: {:.2f} MPa".format(governing["stress"]))
        print("Allowable: {:.2f} MPa".format(governing["allowable"]))
        print("Utilization: {:.1f}%".format(governing["utilization"]))
        print("Margin: {:.1f}%".format(governing["margin"]))

    if failures:
        print()
        print("NODES EXCEEDING LIMITS:")
        for f in failures:
            print("  Node {}: Eq. {}, stress = {:.2f} MPa, allowable = {:.2f} MPa, over by {:.1f}%".format(
                f["node"], f["equation"], f["stress"], f["allowable"], f["over_by"]))

    # Nozzle reactions
    print()
    print("--- Nozzle Reaction Forces (Informational) ---")
    last = n_nodes - 1

    Fx_rpv = F_reactions[0]
    Fy_rpv = F_reactions[1]
    Fz_rpv = F_reactions[2]
    F_mag_rpv = np.sqrt(Fx_rpv**2 + Fy_rpv**2 + Fz_rpv**2)
    Mx_rpv = F_reactions[3]
    My_rpv = F_reactions[4]
    Mz_rpv = F_reactions[5]
    M_mag_rpv = np.sqrt(Mx_rpv**2 + My_rpv**2 + Mz_rpv**2)
    print("RPV nozzle reactions: Fx={:.1f} N, Fy={:.1f} N, Fz={:.1f} N, |F|={:.1f} N, |M|={:.1f} N·mm".format(
        Fx_rpv, Fy_rpv, Fz_rpv, F_mag_rpv, M_mag_rpv))

    i0 = 6 * last
    Fx_cnv = F_reactions[i0]
    Fy_cnv = F_reactions[i0 + 1]
    Fz_cnv = F_reactions[i0 + 2]
    F_mag_cnv = np.sqrt(Fx_cnv**2 + Fy_cnv**2 + Fz_cnv**2)
    Mx_cnv = F_reactions[i0 + 3]
    My_cnv = F_reactions[i0 + 4]
    Mz_cnv = F_reactions[i0 + 5]
    M_mag_cnv = np.sqrt(Mx_cnv**2 + My_cnv**2 + Mz_cnv**2)
    print("CNV nozzle reactions: Fx={:.1f} N, Fy={:.1f} N, Fz={:.1f} N, |F|={:.1f} N, |M|={:.1f} N·mm".format(
        Fx_cnv, Fy_cnv, Fz_cnv, F_mag_cnv, M_mag_cnv))


def write_json_output(output_path, stress_results, overall_pass, governing,
                      failures, u_rpv, u_cnv, F_reactions, u_all, n_nodes):
    """Write full results to a JSON file."""
    def to_list(arr):
        return [float(x) for x in arr]

    def to_native(obj):
        """Convert numpy types to native Python types for JSON serialization."""
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    nodes = []
    for r in stress_results:
        nodes.append({
            "node": int(r["node"]),
            "type": r["type"],
            "Sm_MPa": float(r["Sm"]),
            "Eq9_stress_MPa": float(r["S_eq9"]),
            "Eq9_allowable_MPa": float(r["allowable_eq9"]),
            "Eq9_utilization_pct": float(r["util_eq9"]),
            "Eq9_pass": bool(r["pass_eq9"]),
            "Eq10_stress_MPa": float(r["S_eq10"]),
            "Eq10_allowable_MPa": float(r["allowable_eq10"]),
            "Eq10_utilization_pct": float(r["util_eq10"]),
            "Eq10_pass": bool(r["pass_eq10"]),
            "status": r["status"],
            "displacement_mm": to_list(u_all[6 * r["node"]:6 * r["node"] + 3]),
            "rotation_rad": to_list(u_all[6 * r["node"] + 3:6 * r["node"] + 6]),
        })

    out = {
        "overall_pass": overall_pass,
        "governing": governing,
        "failures": failures,
        "rpv_anchor_displacement_mm": to_list(u_rpv[:3]),
        "cnv_anchor_displacement_mm": to_list(u_cnv[:3]),
        "rpv_reactions": {
            "Fx_N": float(F_reactions[0]),
            "Fy_N": float(F_reactions[1]),
            "Fz_N": float(F_reactions[2]),
            "Mx_Nmm": float(F_reactions[3]),
            "My_Nmm": float(F_reactions[4]),
            "Mz_Nmm": float(F_reactions[5]),
        },
        "cnv_reactions": {
            "Fx_N": float(F_reactions[6 * (n_nodes - 1)]),
            "Fy_N": float(F_reactions[6 * (n_nodes - 1) + 1]),
            "Fz_N": float(F_reactions[6 * (n_nodes - 1) + 2]),
            "Mx_Nmm": float(F_reactions[6 * (n_nodes - 1) + 3]),
            "My_Nmm": float(F_reactions[6 * (n_nodes - 1) + 4]),
            "Mz_Nmm": float(F_reactions[6 * (n_nodes - 1) + 5]),
        },
        "nodes": nodes,
    }

    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)

    print()
    print("JSON results written to: {}".format(output_path))

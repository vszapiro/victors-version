"""Coordinate processing, element classification, and direction vectors."""

import numpy as np


def validate_coordinates(coords):
    """Validate the coordinate array."""
    if len(coords) < 2:
        raise ValueError("At least 2 coordinates are required (got {}).".format(len(coords)))
    for i, c in enumerate(coords):
        if len(c) != 3:
            raise ValueError("Coordinate {} must have 3 components, got {}.".format(i, len(c)))


def compute_elements(coords):
    """Generate elements from consecutive coordinate pairs.

    Returns a list of dicts with keys:
        node_i, node_j, direction, length, d_hat, elem_type
    """
    coords = np.asarray(coords, dtype=float)
    n_nodes = len(coords)
    elements = []

    for e in range(n_nodes - 1):
        d = coords[e + 1] - coords[e]
        L = np.linalg.norm(d)
        if L < 1e-6:
            raise ValueError(
                "Zero-length element between nodes {} and {} "
                "(coordinates are identical).".format(e, e + 1)
            )
        d_hat = d / L
        elements.append({
            "node_i": e,
            "node_j": e + 1,
            "direction": d.copy(),
            "length": L,
            "d_hat": d_hat.copy(),
            "elem_type": "PIPE",  # default; will be updated below
        })

    return elements


def classify_elements(elements, n_nodes):
    """Classify elements as PIPE or ELBOW based on direction changes at interior nodes.

    An interior node k has a direction change if the angle between the incoming
    and outgoing element directions exceeds ~2.5 degrees (|cos_angle| < 0.999).
    Both elements adjacent to a direction-change node are classified as ELBOW.
    """
    elbow_nodes = set()

    for k in range(1, n_nodes - 1):
        d_in = elements[k - 1]["d_hat"]
        d_out = elements[k]["d_hat"]
        cos_angle = np.dot(d_in, d_out)
        if abs(cos_angle) < 0.999:
            elbow_nodes.add(k)
            elements[k - 1]["elem_type"] = "ELBOW"
            elements[k]["elem_type"] = "ELBOW"

    return elements, elbow_nodes


def expand_bends(raw_coords, bend_radius_mm, n_arc_segments=3):
    """Replace each virtual 90-degree corner with an explicit arc discretization.

    User input coordinates are virtual corner points (centerline intersections of
    the two adjacent straight runs). This function:
      - trims each straight run by R = bend_radius_mm at the corner
      - inserts n_arc_segments straight elements along the quarter-circle arc
      - returns expanded coordinates, the set of arc element indices, and the set
        of tangent-point node indices (T_in and T_out for each bend)

    Tangent points are the boundary nodes where the arc meets the straight run.
    They use straight-pipe stress indices even though they border ELBOW elements.
    Only the interior arc nodes (0 < θ < π/2) receive ELBOW stress indices.

    The arc centre O = V - R*d_in + R*d_out (exact for a 90-degree elbow).
    Arc parametrisation: P(θ) = O + R*(cos θ*(-d_out) + sin θ*d_in), θ ∈ [0, π/2].

    Args:
        raw_coords: (N, 3) user-supplied virtual corner coordinates.
        bend_radius_mm: C-dimension of the 90-degree elbow = arc centre-line radius R.
        n_arc_segments: number of straight elements discretising each arc (default 3).

    Returns:
        expanded: (M, 3) array of expanded node coordinates.
        elbow_elem_indices: set of element indices (0-based) that represent arc
                            segments and should receive elem_type = 'ELBOW'.
        t_in_indices: set of node indices for EL-IN (inlet tangent) nodes.
        t_out_indices: set of node indices for EL-OUT (outlet tangent) nodes.
        Both tangent sets use straight-pipe stress indices despite bordering ELBOW elements.
    """
    raw_coords = np.asarray(raw_coords, dtype=float)
    R = float(bend_radius_mm)
    expanded = [raw_coords[0].copy()]
    elbow_elem_indices = set()
    t_in_indices = set()
    t_out_indices = set()

    for k in range(1, len(raw_coords) - 1):
        V = raw_coords[k]
        P_prev = raw_coords[k - 1]
        P_next = raw_coords[k + 1]

        d_in_vec = V - P_prev
        d_out_vec = P_next - V
        L_in = np.linalg.norm(d_in_vec)
        L_out = np.linalg.norm(d_out_vec)

        if L_in < 1e-9 or L_out < 1e-9:
            raise ValueError("Zero-length segment adjacent to raw node {}.".format(k))

        d_in = d_in_vec / L_in
        d_out = d_out_vec / L_out
        cos_angle = np.dot(d_in, d_out)

        if abs(cos_angle) > 0.999:
            # Collinear: straight-through node, keep as-is
            expanded.append(V.copy())
            continue

        if abs(cos_angle) >= 0.174:
            # Direction change exists but is not near 90 degrees — unsupported
            raise ValueError(
                "Corner at raw node {} is not a 90-degree bend "
                "(cos(angle) = {:.4f}). Only 90-degree elbows are supported. "
                "Adjust the routing or remove this node.".format(k, cos_angle))

        # --- 90-degree elbow ---
        T_in = V - R * d_in
        T_out = V + R * d_out
        O = V - R * d_in + R * d_out   # arc centre

        # Validate: incoming trimmed segment must have positive length
        dist_in = np.linalg.norm(T_in - np.asarray(expanded[-1]))
        if dist_in < 1e-3:
            raise ValueError(
                "Incoming segment before corner node {} is too short after "
                "elbow trimming ({:.3f} mm remaining).".format(k, dist_in))

        # Validate: outgoing raw segment must be longer than R
        if R >= L_out - 1e-3:
            raise ValueError(
                "Outgoing segment after corner node {} is too short for elbow "
                "trimming (raw length = {:.1f} mm, need > {:.1f} mm).".format(
                    k, L_out, R))

        # Insert T_in — elbow inlet tangent point, uses straight-pipe stress indices.
        t_in_idx = len(expanded)
        expanded.append(T_in.copy())
        t_in_indices.add(t_in_idx)

        # Insert arc nodes; each arc segment becomes an ELBOW element.
        # The last arc node (seg == n_arc_segments, θ = π/2) is T_out.
        for seg in range(1, n_arc_segments + 1):
            theta = (np.pi / 2.0) * seg / n_arc_segments
            P_arc = O + R * (np.cos(theta) * (-d_out) + np.sin(theta) * d_in)
            node_idx = len(expanded)
            expanded.append(P_arc.copy())
            elbow_elem_indices.add(node_idx - 1)  # element from previous node

        # expanded[-1] is T_out — elbow outlet tangent point, uses straight-pipe indices.
        t_out_indices.add(len(expanded) - 1)

    expanded.append(raw_coords[-1].copy())
    return np.array(expanded, dtype=float), elbow_elem_indices, t_in_indices, t_out_indices


def get_node_types(elements, n_nodes, elbow_nodes,
                   t_in_indices=None, t_out_indices=None):
    """Determine the type label for each node (for reporting).

    Returns a list of strings: 'NOZZLE', 'PIPE', 'EL-IN', 'EL-ARC', 'EL-OUT'.
      NOZZLE  — RPV/CNV anchor nodes
      PIPE    — purely straight-run nodes
      EL-IN   — elbow inlet tangent point (straight-pipe stress indices)
      EL-ARC  — arc interior node (elbow stress indices)
      EL-OUT  — elbow outlet tangent point (straight-pipe stress indices)
    """
    node_types = ["PIPE"] * n_nodes
    node_types[0] = "NOZZLE"
    node_types[-1] = "NOZZLE"
    for k in (elbow_nodes or set()):
        node_types[k] = "EL-ARC"
    for k in (t_in_indices or set()):
        node_types[k] = "EL-IN"
    for k in (t_out_indices or set()):
        node_types[k] = "EL-OUT"
    return node_types

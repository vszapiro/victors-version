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


def get_node_types(elements, n_nodes, elbow_nodes):
    """Determine the type label for each node (for reporting).

    Returns a list of strings: 'NOZZLE', 'ELBOW', or 'PIPE'.
    """
    node_types = ["PIPE"] * n_nodes
    node_types[0] = "NOZZLE"
    node_types[-1] = "NOZZLE"
    for k in elbow_nodes:
        node_types[k] = "ELBOW"
    return node_types

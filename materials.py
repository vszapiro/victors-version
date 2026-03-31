"""Material property handling and ASME NB-3681(a)-1 stress index lookups."""

import numpy as np

# ASME Table NB-3681(a)-1 for curved pipe / butt-welding elbows
# Columns: h, B1, B2, C2
_ELBOW_TABLE = np.array([
    [0.20, 0.034, 2.870, 4.295],
    [0.25, 0.037, 2.630, 3.935],
    [0.30, 0.039, 2.480, 3.710],
    [0.35, 0.041, 2.360, 3.530],
    [0.40, 0.043, 2.270, 3.390],
    [0.50, 0.045, 2.120, 3.170],
    [0.60, 0.048, 2.000, 2.990],
    [0.70, 0.050, 1.910, 2.860],
    [0.80, 0.052, 1.840, 2.740],
    [0.90, 0.053, 1.780, 2.660],
    [1.00, 0.055, 1.730, 2.590],
])


def get_stress_indices_straight():
    """Return stress indices for straight pipe elements."""
    return {"B1": 0.5, "B2": 1.0, "C1": 1.0, "C2": 1.0}


def get_stress_indices_elbow(h):
    """Return stress indices for elbow elements by interpolating the ASME table.

    For h > 1.0, uses values at h = 1.0 (conservative).
    For h < 0.20, uses values at h = 0.20 (conservative).
    """
    h_vals = _ELBOW_TABLE[:, 0]
    B1_vals = _ELBOW_TABLE[:, 1]
    B2_vals = _ELBOW_TABLE[:, 2]
    C2_vals = _ELBOW_TABLE[:, 3]

    h_clamped = np.clip(h, h_vals[0], h_vals[-1])

    B1 = float(np.interp(h_clamped, h_vals, B1_vals))
    B2 = float(np.interp(h_clamped, h_vals, B2_vals))
    C2 = float(np.interp(h_clamped, h_vals, C2_vals))

    return {"B1": B1, "B2": B2, "C1": 1.0, "C2": C2}


def compute_pipe_section_properties(inner_diameter_mm, wall_thickness_mm):
    """Compute cross-section properties for a hollow circular pipe."""
    OD = inner_diameter_mm + 2.0 * wall_thickness_mm
    ID = inner_diameter_mm
    A = (np.pi / 4.0) * (OD**2 - ID**2)
    I = (np.pi / 64.0) * (OD**4 - ID**4)
    J = (np.pi / 32.0) * (OD**4 - ID**4)
    r_m = (OD - wall_thickness_mm) / 2.0
    return {
        "OD": OD,
        "ID": ID,
        "A": A,
        "I": I,
        "J": J,
        "r_m": r_m,
    }


def compute_shear_area(section):
    """Compute effective shear area for Timoshenko beam theory.

    A_s = A / (1.1 + 0.1*(Di/Do)^2)
    """
    Di = section["ID"]
    Do = section["OD"]
    A_s = section["A"] / (1.1 + 0.1 * (Di / Do) ** 2)
    return A_s


def compute_elbow_flexibility(wall_thickness_mm, bend_radius_mm, r_m,
                               design_pressure_MPa, elastic_modulus_MPa):
    """Compute elbow flexibility factor per NB-3686.2 with pressure correction."""
    t = wall_thickness_mm
    R = bend_radius_mm
    h = t * R / (r_m**2)

    # Base flexibility factor
    k_f_base = 1.65 / h

    # Pressure correction (NB-3686)
    X_k = 6.0 * (r_m / t) ** (4.0 / 3.0) * (R / r_m) ** (1.0 / 3.0)
    pressure_correction = 1.0 / (1.0 + (design_pressure_MPa * r_m) / (t * elastic_modulus_MPa) * X_k)

    k_f = k_f_base * pressure_correction
    if k_f < 1.0:
        k_f = 1.0

    return k_f, h

"""Material property handling and ASME NB-3681(a)-1 stress index lookups."""

import numpy as np

def get_stress_indices_straight():
    """Return stress indices for straight pipe elements."""
    return {"B1": 0.5, "B2": 1.0, "C1": 1.0, "C2": 1.0}


def get_stress_indices_elbow(h, R, r_m):
    """Return stress indices for elbow elements per NB-3683.7 formulas.

    h  = pipe-bend characteristic = t*R/r_m^2  (NB-3683.2)
    R  = bend radius (centerline), mm
    r_m = mean pipe radius, mm

    Primary indices (NB-3683.7):
        B1 = -0.1 + 0.4*h,  clamped [0, 0.5]
        B2 = 1.30 / h^(2/3), clamped min 1.0

    Primary-plus-secondary indices (NB-3683.7):
        C1 = (2R - r_m) / (2*(R - r_m)),  no clamp
        C2 = 1.95 / h^(2/3), clamped min 1.5
    """
    B1 = max(0.0, min(0.5, -0.1 + 0.4 * h))
    B2 = max(1.0, 1.30 / h ** (2.0 / 3.0))
    C1 = (2.0 * R - r_m) / (2.0 * (R - r_m))
    C2 = max(1.5, 1.95 / h ** (2.0 / 3.0))
    return {"B1": B1, "B2": B2, "C1": C1, "C2": C2}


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

"""
╔══════════════════════════════════════════════════════════════════════╗
║  H.A.L.O. — Hybrid Autonomous LEO Operations                        ║
║  Team STARBOLDS | National Space Hackathon 2026 | IIT Delhi          ║
╠══════════════════════════════════════════════════════════════════════╣
║  physics.py — Orbital Mechanics & Numerical Integration Engine       ║
║                                                                      ║
║  Implements the physics core that all other modules depend on:       ║
║                                                                      ║
║  • J2 Perturbation Model                                             ║
║      Earth's equatorial bulge causes nodal regression and apsidal    ║
║      precession. Without J2, predicted positions drift by km/hour.   ║
║      Formula: a_J2 = (3/2) * J2 * µ * Re² / |r|⁵ * [x,y,z] terms  ║
║                                                                      ║
║  • RK4 Numerical Integrator                                          ║
║      4th-order Runge-Kutta integration of the full equations of      ║
║      motion. Chosen over simpler Euler/RK2 for stability over        ║
║      multi-orbit (24hr) propagation windows.                         ║
║                                                                      ║
║  • RTN ↔ ECI Frame Conversion                                        ║
║      Maneuvers are planned in the satellite's local RTN frame        ║
║      (Radial-Transverse-Normal) then rotated to ECI for execution.   ║
║      Transverse burns are preferred — most fuel-efficient.           ║
║                                                                      ║
║  • Tsiolkovsky Rocket Equation                                       ║
║      ΔM = M_wet * (1 - e^(-|ΔV| / Isp*g0))                         ║
║      Every burn depletes propellant mass. Mass decreases make        ║
║      subsequent burns slightly more efficient (tracked per sat).     ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import List, Tuple
import math

MU = 398600.4418
RE = 6378.137
J2 = 1.08263e-3
G0 = 9.80665
ISP = 300.0
DRY_MASS = 500.0


# ── J2 Acceleration ─────────────────────────────────────────────
def j2_acceleration(r: np.ndarray) -> np.ndarray:
    """
    Compute J2 perturbation acceleration vector in ECI frame.
    r: position vector [x, y, z] in km
    Returns acceleration in km/s²
    """
    x, y, z = r
    r_norm = np.linalg.norm(r)
    factor = (3/2) * J2 * MU * RE**2 / r_norm**5
    z2_r2 = (z / r_norm)**2

    ax = factor * x * (5 * z2_r2 - 1)
    ay = factor * y * (5 * z2_r2 - 1)
    az = factor * z * (5 * z2_r2 - 3)
    return np.array([ax, ay, az])


# ── Equations of Motion ─────────────────────────────────────────
def eom(state: np.ndarray) -> np.ndarray:
    """
    Equations of motion: 6D state [x,y,z,vx,vy,vz]
    Returns derivative [vx,vy,vz,ax,ay,az]
    """
    r = state[:3]
    v = state[3:]
    r_norm = np.linalg.norm(r)
    a_grav = -(MU / r_norm**3) * r
    a_j2 = j2_acceleration(r)
    a_total = a_grav + a_j2
    return np.concatenate([v, a_total])


# ── RK4 Integrator ──────────────────────────────────────────────
def rk4_step(state: np.ndarray, dt: float) -> np.ndarray:
    """
    Single RK4 integration step.
    state: [x,y,z,vx,vy,vz]
    dt: time step in seconds
    Returns new state after dt seconds.
    """
    k1 = eom(state)
    k2 = eom(state + 0.5 * dt * k1)
    k3 = eom(state + 0.5 * dt * k2)
    k4 = eom(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def propagate(r: List[float], v: List[float], dt_seconds: float,
              substeps: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Propagate an object's state forward by dt_seconds using RK4.
    Uses substeps for accuracy on large time steps.
    Returns (new_r, new_v) as numpy arrays.
    """
    state = np.array(r + v, dtype=float)
    sub_dt = dt_seconds / substeps
    for _ in range(substeps):
        state = rk4_step(state, sub_dt)
    return state[:3], state[3:]


# ── RTN ↔ ECI Frame Conversion ──────────────────────────────────
def eci_to_rtn_matrix(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Build rotation matrix from ECI to RTN (Radial-Transverse-Normal).
    R: radial (r̂), T: transverse (along velocity), N: normal (r̂×v̂)
    """
    r_hat = r / np.linalg.norm(r)
    h = np.cross(r, v)
    n_hat = h / np.linalg.norm(h)
    t_hat = np.cross(n_hat, r_hat)
    # Rows: R, T, N unit vectors
    return np.array([r_hat, t_hat, n_hat])


def rtn_to_eci(dv_rtn: np.ndarray, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Convert a delta-V vector from RTN frame to ECI frame.
    dv_rtn: [dR, dT, dN] in km/s
    Returns dv_eci: [dvx, dvy, dvz] in km/s
    """
    M = eci_to_rtn_matrix(r, v)
    return M.T @ dv_rtn


def eci_to_rtn(vec_eci: np.ndarray, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Convert ECI vector to RTN components."""
    M = eci_to_rtn_matrix(r, v)
    return M @ vec_eci


# ── ECI → Lat/Lon/Alt ───────────────────────────────────────────
def eci_to_latlon(r_eci: np.ndarray, gmst_deg: float = 0.0) -> Tuple[float, float, float]:
    """
    Convert ECI position to geographic lat/lon/alt.
    gmst_deg: Greenwich Mean Sidereal Time in degrees (simplified: 0 for demo)
    Returns (lat_deg, lon_deg, alt_km)
    """
    x, y, z = r_eci
    r_norm = np.linalg.norm(r_eci)

    # Latitude
    lat = math.degrees(math.asin(z / r_norm))

    # Longitude (account for Earth rotation)
    lon_eci = math.degrees(math.atan2(y, x))
    lon = (lon_eci - gmst_deg + 180) % 360 - 180

    alt = r_norm - RE
    return lat, lon, alt


# ── Tsiolkovsky Rocket Equation ─────────────────────────────────
def tsiolkovsky(wet_mass_kg: float, dv_km_s: float) -> float:
    """
    Compute propellant mass consumed for a given delta-V burn.
    dv_km_s: delta-V magnitude in km/s
    Returns delta_m in kg (mass consumed).
    """
    dv_m_s = dv_km_s * 1000.0
    exhaust_v = ISP * G0  # m/s
    delta_m = wet_mass_kg * (1 - math.exp(-dv_m_s / exhaust_v))
    return delta_m


# ── Orbital Elements from State Vector ──────────────────────────
def state_to_elements(r: np.ndarray, v: np.ndarray) -> dict:
    """
    Convert ECI state vector to classical orbital elements.
    Returns dict with: a (km), e, i (deg), raan (deg), omega (deg), nu (deg)
    """
    r_norm = np.linalg.norm(r)
    v_norm = np.linalg.norm(v)

    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)

    # Eccentricity vector
    e_vec = ((v_norm**2 - MU/r_norm) * r - np.dot(r, v) * v) / MU
    e = np.linalg.norm(e_vec)

    # Semi-major axis
    energy = v_norm**2 / 2 - MU / r_norm
    a = -MU / (2 * energy)

    # Inclination
    i = math.degrees(math.acos(np.clip(h[2] / h_norm, -1, 1)))

    # RAAN
    n_vec = np.cross([0, 0, 1], h)
    n_norm = np.linalg.norm(n_vec)
    if n_norm > 1e-10:
        raan = math.degrees(math.acos(np.clip(n_vec[0] / n_norm, -1, 1)))
        if n_vec[1] < 0:
            raan = 360 - raan
    else:
        raan = 0.0

    # Argument of perigee
    if n_norm > 1e-10 and e > 1e-10:
        omega = math.degrees(math.acos(np.clip(np.dot(n_vec, e_vec) / (n_norm * e), -1, 1)))
        if e_vec[2] < 0:
            omega = 360 - omega
    else:
        omega = 0.0

    # True anomaly
    if e > 1e-10:
        nu = math.degrees(math.acos(np.clip(np.dot(e_vec, r) / (e * r_norm), -1, 1)))
        if np.dot(r, v) < 0:
            nu = 360 - nu
    else:
        nu = 0.0

    return {"a": a, "e": e, "i": i, "raan": raan, "omega": omega, "nu": nu}


# ── Orbital Period ───────────────────────────────────────────────
def orbital_period(a_km: float) -> float:
    """Return orbital period in seconds given semi-major axis in km."""
    return 2 * math.pi * math.sqrt(a_km**3 / MU)

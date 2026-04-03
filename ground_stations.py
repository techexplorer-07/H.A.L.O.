"""
╔══════════════════════════════════════════════════════════════════════╗
║  H.A.L.O. — Hybrid Autonomous LEO Operations                        ║
║  Team STARBOLDS | National Space Hackathon 2026 | IIT Delhi          ║
╠══════════════════════════════════════════════════════════════════════╣
║  ground_stations.py — Ground Network & Communication Window Manager  ║
║                                                                      ║
║  Satellites cannot receive burn commands during blackout zones —     ║
║  deep ocean passes, polar passes with no station coverage.           ║
║  H.A.L.O. pre-computes LOS windows so maneuvers are always          ║
║  uploaded before the satellite goes dark.                            ║
║                                                                      ║
║  Network: 6 stations from the PS dataset (ISTRAC, Svalbard,          ║
║  Goldstone, Punta Arenas, IIT Delhi, McMurdo)                        ║
║                                                                      ║
║  LOS check uses elevation angle geometry:                            ║
║    el = arcsin( dot(sat - gs, zenith) / |sat - gs| )                 ║
║  A station is visible if el ≥ its minimum elevation mask angle.      ║
║                                                                      ║
║  Earth rotation is modeled via GMST (Greenwich Mean Sidereal Time)   ║
║  so ground station positions rotate correctly relative to ECI.       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import math
import numpy as np
from typing import List, Tuple, Optional

RE = 6378.137  # km

# Hardcoded ground station network from PS
GROUND_STATIONS = [
    {"id": "GS-001", "name": "ISTRAC_Bengaluru",    "lat": 13.0333,  "lon": 77.5167,  "elev_m": 820,  "min_el": 5.0},
    {"id": "GS-002", "name": "Svalbard_Sat_Station", "lat": 78.2297,  "lon": 15.4077,  "elev_m": 400,  "min_el": 5.0},
    {"id": "GS-003", "name": "Goldstone_Tracking",   "lat": 35.4266,  "lon": -116.890, "elev_m": 1000, "min_el": 10.0},
    {"id": "GS-004", "name": "Punta_Arenas",         "lat": -53.150,  "lon": -70.9167, "elev_m": 30,   "min_el": 5.0},
    {"id": "GS-005", "name": "IIT_Delhi_Ground_Node", "lat": 28.5450, "lon": 77.1926,  "elev_m": 225,  "min_el": 15.0},
    {"id": "GS-006", "name": "McMurdo_Station",       "lat": -77.8463,"lon": 166.6682, "elev_m": 10,   "min_el": 5.0},
]


def latlon_to_ecef(lat_deg: float, lon_deg: float, alt_km: float = 0.0) -> np.ndarray:
    """Convert geodetic lat/lon/alt to ECEF (≈ ECI for short windows)."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    r = RE + alt_km
    x = r * math.cos(lat) * math.cos(lon)
    y = r * math.cos(lat) * math.sin(lon)
    z = r * math.sin(lat)
    return np.array([x, y, z])


def elevation_angle(sat_eci: np.ndarray, gs_ecef: np.ndarray) -> float:
    """
    Compute elevation angle of satellite as seen from ground station.
    Returns angle in degrees. Positive = above horizon.
    """
    # Vector from ground station to satellite
    diff = sat_eci - gs_ecef
    # Ground station zenith direction
    zenith = gs_ecef / np.linalg.norm(gs_ecef)
    # Range vector magnitude
    diff_norm = np.linalg.norm(diff)
    if diff_norm < 1e-9:
        return 90.0
    # Elevation = angle between diff and local horizon plane
    sin_el = np.dot(diff, zenith) / diff_norm
    return math.degrees(math.asin(np.clip(sin_el, -1, 1)))


def has_line_of_sight(
    sat_r_eci: List[float],
    gmst_deg: float = 0.0
) -> Tuple[bool, Optional[str]]:
    """
    Check if a satellite has line-of-sight to at least one ground station.
    Returns (has_los: bool, station_id: str or None).
    gmst_deg: simplified Earth rotation offset.
    """
    sat = np.array(sat_r_eci)

    for gs in GROUND_STATIONS:
        # Rotate ground station by Earth's current orientation
        lon_eci = gs["lon"] - gmst_deg
        gs_ecef = latlon_to_ecef(gs["lat"], lon_eci, gs["elev_m"] / 1000.0)

        el = elevation_angle(sat, gs_ecef)
        if el >= gs["min_el"]:
            return True, gs["id"]

    return False, None


def get_visible_stations(
    sat_r_eci: List[float],
    gmst_deg: float = 0.0
) -> List[dict]:
    """Return all ground stations with LOS to this satellite."""
    sat = np.array(sat_r_eci)
    visible = []
    for gs in GROUND_STATIONS:
        lon_eci = gs["lon"] - gmst_deg
        gs_ecef = latlon_to_ecef(gs["lat"], lon_eci, gs["elev_m"] / 1000.0)
        el = elevation_angle(sat, gs_ecef)
        if el >= gs["min_el"]:
            visible.append({**gs, "elevation_deg": round(el, 2)})
    return visible


def next_los_window(
    sat_r: List[float], sat_v: List[float],
    lookahead: float = 5400.0,
    dt: float = 30.0,
    gmst_deg: float = 0.0
) -> Optional[float]:
    """
    Find next time (seconds from now) when satellite enters a LOS window.
    Used for blackout zone planning.
    Returns seconds until next window, or None if no window found.
    """
    from physics import rk4_step
    state = np.array(sat_r + sat_v, dtype=float)
    t = 0.0
    currently_visible, _ = has_line_of_sight(state[:3].tolist(), gmst_deg)

    while t <= lookahead:
        state = rk4_step(state, dt)
        t += dt
        gmst_now = gmst_deg + (t * 360 / 86164.1)  # Earth rotates ~360°/sidereal day
        visible, _ = has_line_of_sight(state[:3].tolist(), gmst_now % 360)
        if visible and not currently_visible:
            return t
        currently_visible = visible

    return None


def gmst_from_datetime(dt) -> float:
    """
    Approximate GMST (Greenwich Mean Sidereal Time) in degrees.
    Simplified linear model from J2000 epoch.
    """
    from datetime import datetime, timezone
    J2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    days = (dt - J2000).total_seconds() / 86400.0
    gmst = (280.46061837 + 360.98564736629 * days) % 360
    return gmst

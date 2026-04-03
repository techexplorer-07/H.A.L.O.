"""
╔══════════════════════════════════════════════════════════════════════╗
║  H.A.L.O. — Hybrid Autonomous LEO Operations                        ║
║  Team STARBOLDS | National Space Hackathon 2026 | IIT Delhi          ║
╠══════════════════════════════════════════════════════════════════════╣
║  state.py — Digital Twin Constellation State Store                   ║
║                                                                      ║
║  Every satellite in H.A.L.O. is modeled as a Digital Twin —         ║
║  a software replica that mirrors the physical satellite's full       ║
║  kinematic and resource state in real time.                          ║
║                                                                      ║
║  Each Digital Twin tracks:                                           ║
║    • ECI state vector [x, y, z, vx, vy, vz]                         ║
║    • Propellant mass (fuel_kg) — depleted by Tsiolkovsky eq.        ║
║    • Wet mass (wet_mass_kg) — decreases as fuel burns               ║
║    • Nominal orbital slot — original position for station-keeping   ║
║    • Outage seconds — time spent outside 10km station box           ║
║    • Total ΔV consumed — for fuel efficiency scoring                ║
║    • Last burn time — enforces 600s thruster cooldown               ║
║    • Operational status — NOMINAL / DRIFTING / CRITICAL / EOL       ║
║                                                                      ║
║  Physical constants match the PS specification exactly:              ║
║    µ = 398600.4418 km³/s²  |  Re = 6378.137 km  |  J2 = 1.08263e-3 ║
║    Isp = 300s  |  mdry = 500kg  |  mfuel_init = 50kg               ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

# ── Physical Constants ──────────────────────────────────────────
MU = 398600.4418          # km³/s²  Earth gravitational parameter
RE = 6378.137             # km      Earth radius
J2 = 1.08263e-3           # J2 perturbation coefficient
G0 = 9.80665              # m/s²    standard gravity
ISP = 300.0               # s       specific impulse
DRY_MASS = 500.0          # kg
INIT_FUEL = 50.0          # kg
MAX_DV = 0.015            # km/s    max delta-v per burn (15 m/s)
COOLDOWN = 600.0          # s       thruster cooldown
STATION_BOX = 10.0        # km      station-keeping radius
CRIT_THRESHOLD = 0.100    # km      collision threshold (100 m)
EOL_FUEL_RATIO = 0.05     # 5% fuel = end of life
SIGNAL_LATENCY = 10.0     # s       uplink latency

# ── Global State ────────────────────────────────────────────────
_sim_time: datetime = datetime.now(timezone.utc)

_satellites: Dict[str, dict] = {}   # id → satellite dict
_debris: Dict[str, dict] = {}       # id → debris dict
_maneuver_queue: List[dict] = []    # pending burns
_cdm_warnings: List[dict] = []      # active conjunction warnings
_event_log: List[dict] = []         # audit trail
_collisions_total: int = 0
_maneuvers_executed: int = 0


def get_sim_time() -> datetime:
    return _sim_time


def set_sim_time(t: datetime):
    global _sim_time
    _sim_time = t


def advance_sim_time(seconds: float):
    global _sim_time
    from datetime import timedelta
    _sim_time = _sim_time + timedelta(seconds=seconds)


def get_satellites() -> Dict[str, dict]:
    return _satellites


def get_debris() -> Dict[str, dict]:
    return _debris


def get_maneuver_queue() -> List[dict]:
    return _maneuver_queue


def get_cdm_warnings() -> List[dict]:
    return _cdm_warnings


def set_cdm_warnings(warnings: List[dict]):
    global _cdm_warnings
    _cdm_warnings = warnings


def get_event_log() -> List[dict]:
    return _event_log


def log_event(event_type: str, details: dict):
    _event_log.append({
        "time": _sim_time.isoformat(),
        "type": event_type,
        "details": details,
    })
    if len(_event_log) > 1000:
        _event_log.pop(0)


def upsert_object(obj_id: str, obj_type: str, r: dict, v: dict, timestamp: str):
    """Insert or update a satellite or debris object from telemetry."""
    state_vec = {
        "id": obj_id,
        "type": obj_type,
        "r": [r["x"], r["y"], r["z"]],   # km
        "v": [v["x"], v["y"], v["z"]],   # km/s
        "last_update": timestamp,
    }
    if obj_type == "DEBRIS":
        _debris[obj_id] = state_vec
    else:
        if obj_id not in _satellites:
            # Initialize new satellite with full twin state
            state_vec.update({
                "fuel_kg": INIT_FUEL,
                "wet_mass_kg": DRY_MASS + INIT_FUEL,
                "status": "NOMINAL",
                "last_burn_time": None,
                "nominal_slot": [r["x"], r["y"], r["z"]],  # first seen = nominal
                "outage_seconds": 0.0,
                "dv_total_km_s": 0.0,
                "collisions_avoided": 0,
            })
        else:
            # Update kinematics only
            _satellites[obj_id]["r"] = state_vec["r"]
            _satellites[obj_id]["v"] = state_vec["v"]
            _satellites[obj_id]["last_update"] = timestamp
            return
        _satellites[obj_id] = state_vec


def pop_due_maneuvers(up_to_time: datetime) -> List[dict]:
    """Remove and return all maneuvers scheduled at or before up_to_time."""
    global _maneuver_queue
    due = [m for m in _maneuver_queue if m["burn_time"] <= up_to_time]
    _maneuver_queue = [m for m in _maneuver_queue if m["burn_time"] > up_to_time]
    due.sort(key=lambda m: m["burn_time"])
    return due


def increment_collisions():
    global _collisions_total
    _collisions_total += 1


def increment_maneuvers():
    global _maneuvers_executed
    _maneuvers_executed += 1


def get_stats() -> dict:
    return {
        "collisions_total": _collisions_total,
        "maneuvers_executed": _maneuvers_executed,
        "active_satellites": len(_satellites),
        "tracked_debris": len(_debris),
        "pending_maneuvers": len(_maneuver_queue),
    }


def init_demo_constellation(n: int = 6):
    """
    Seed realistic LEO satellites for demo/testing.
    Circular orbits at ~550 km altitude (Starlink-like).
    """
    import numpy as np
    import math

    ALT = 550.0          # km above surface
    R_ORBIT = RE + ALT   # km from Earth center
    V_CIRC = math.sqrt(MU / R_ORBIT)  # km/s circular velocity

    for i in range(n):
        sat_id = f"SAT-Alpha-{i+1:02d}"
        # Distribute satellites evenly in RAAN (different orbital planes)
        raan = math.radians(i * (360 / n))
        # True anomaly offset
        nu = math.radians(i * 30)

        # ECI position: inclined orbit (51.6 deg like ISS)
        inc = math.radians(51.6)
        x = R_ORBIT * (math.cos(raan) * math.cos(nu) - math.sin(raan) * math.sin(nu) * math.cos(inc))
        y = R_ORBIT * (math.sin(raan) * math.cos(nu) + math.cos(raan) * math.sin(nu) * math.cos(inc))
        z = R_ORBIT * math.sin(nu) * math.sin(inc)

        # Velocity (perpendicular to position in orbital plane)
        vx = V_CIRC * (-math.cos(raan) * math.sin(nu) - math.sin(raan) * math.cos(nu) * math.cos(inc))
        vy = V_CIRC * (-math.sin(raan) * math.sin(nu) + math.cos(raan) * math.cos(nu) * math.cos(inc))
        vz = V_CIRC * math.cos(nu) * math.sin(inc)

        upsert_object(
            sat_id, "SATELLITE",
            {"x": x, "y": y, "z": z},
            {"x": vx, "y": vy, "z": vz},
            _sim_time.isoformat()
        )

    # Seed some debris
    for j in range(20):
        deb_id = f"DEB-{90000 + j}"
        angle = math.radians(j * 18 + 5)
        r_deb = RE + np.random.uniform(400, 700)
        v_deb = math.sqrt(MU / r_deb) * np.random.uniform(0.97, 1.03)
        inc_d = math.radians(np.random.uniform(40, 70))

        x = r_deb * math.cos(angle)
        y = r_deb * math.sin(angle) * math.cos(inc_d)
        z = r_deb * math.sin(angle) * math.sin(inc_d)
        vx = -v_deb * math.sin(angle)
        vy = v_deb * math.cos(angle) * math.cos(inc_d)
        vz = v_deb * math.cos(angle) * math.sin(inc_d)

        upsert_object(
            deb_id, "DEBRIS",
            {"x": x, "y": y, "z": z},
            {"x": vx, "y": vy, "z": vz},
            _sim_time.isoformat()
        )

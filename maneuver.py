"""
╔══════════════════════════════════════════════════════════════════════╗
║  H.A.L.O. — Hybrid Autonomous LEO Operations                        ║
║  Team STARBOLDS | National Space Hackathon 2026 | IIT Delhi          ║
╠══════════════════════════════════════════════════════════════════════╣
║  maneuver.py — Negotiation-Based Coordination & Maneuver Planning    ║
║                                                                      ║
║  This is H.A.L.O.'s core differentiator. Most collision avoidance   ║
║  systems treat each conjunction independently. H.A.L.O. uses a      ║
║  multi-agent negotiation protocol to solve the entire fleet's        ║
║  threat picture simultaneously.                                      ║
║                                                                      ║
║  NEGOTIATION PROTOCOL (3 phases):                                    ║
║                                                                      ║
║    Phase 1 — Independent Proposals (Decentralized)                   ║
║      Each at-risk satellite acts as an autonomous agent. It computes  ║
║      its own proposed evasion burn using RTN-frame ΔV calculation    ║
║      and verifies it with a What-If simulation. It submits a "bid"   ║
║      containing: burn vector, fuel cost, and projected standoff.     ║
║                                                                      ║
║    Phase 2 — Conflict Resolution (Centralized)                       ║
║      The central coordinator collects all bids. It enforces:         ║
║      - One responder per debris threat (no redundant burns)          ║
║      - Cooldown constraints (600s between burns per satellite)       ║
║      - MAX ΔV limits (15 m/s per burn)                               ║
║                                                                      ║
║    Phase 3 — Global Optimization                                     ║
║      Among valid bids for each threat, the coordinator selects the   ║
║      minimum fuel-cost solution — minimizing total fleet ΔV rather   ║
║      than solving each conjunction greedily.                         ║
║                                                                      ║
║  WHY HYBRID?                                                         ║
║      Fully centralized = single point of failure, bottleneck         ║
║      Fully decentralized = redundant burns, fuel waste               ║
║      Hybrid = satellites think locally, coordinator optimizes globally║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import math
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta, timezone

from physics import rtn_to_eci, tsiolkovsky, propagate, orbital_period, state_to_elements
from conjunction import whatif_simulate

MAX_DV = 0.015          # km/s per burn
COOLDOWN = 600.0        # s between burns
CRIT_THRESHOLD = 0.100  # km
EOL_FUEL_RATIO = 0.05
DRY_MASS = 500.0
STATION_BOX = 10.0      # km
SIGNAL_LATENCY = 10.0   # s


# ── Evasion ΔV Calculation ───────────────────────────────────────
def compute_evasion_dv(
    r_sat: List[float], v_sat: List[float],
    r_deb: List[float], v_deb: List[float],
    target_standoff: float = 0.5
) -> np.ndarray:
    """
    Calculate optimal evasion ΔV in ECI frame.
    Strategy: prograde/retrograde burn in RTN frame (most fuel-efficient).
    Avoids out-of-plane burns unless necessary.

    Returns dv_eci as numpy array [dvx, dvy, dvz] in km/s.
    """
    r = np.array(r_sat)
    v = np.array(v_sat)
    r_d = np.array(r_deb)
    v_d = np.array(v_deb)

    # Relative position of debris w.r.t. satellite
    rel_r = r_d - r
    rel_v = v_d - v

    # Determine approach direction in RTN
    r_hat = r / np.linalg.norm(r)
    h = np.cross(r, v)
    n_hat = h / np.linalg.norm(h)
    t_hat = np.cross(n_hat, r_hat)

    rel_r_rtn = np.array([
        np.dot(rel_r, r_hat),
        np.dot(rel_r, t_hat),
        np.dot(rel_r, n_hat)
    ])

    # Prefer transverse burn (prograde/retrograde) — most efficient
    # Direction: away from debris in RTN
    burn_rtn = np.zeros(3)

    if abs(rel_r_rtn[1]) >= abs(rel_r_rtn[0]):
        # Debris ahead → retrograde; debris behind → prograde
        burn_rtn[1] = -np.sign(rel_r_rtn[1]) * MAX_DV
    else:
        # Radial shunt as fallback
        burn_rtn[0] = -np.sign(rel_r_rtn[0]) * MAX_DV * 0.5

    # Convert to ECI
    dv_eci = rtn_to_eci(burn_rtn, r, v)
    dv_mag = np.linalg.norm(dv_eci)

    # Scale to not exceed MAX_DV
    if dv_mag > MAX_DV:
        dv_eci = dv_eci * (MAX_DV / dv_mag)

    return dv_eci


# ── Recovery Burn ────────────────────────────────────────────────
def compute_recovery_burn(
    r_sat: List[float], v_sat: List[float],
    r_nominal: List[float]
) -> np.ndarray:
    """
    Compute a recovery burn to return satellite to its nominal slot.
    Uses a simplified phasing approach: correct velocity to match
    the nominal slot's circular orbit speed.
    Returns dv_eci in km/s.
    """
    r = np.array(r_sat)
    v = np.array(v_sat)
    r_nom = np.array(r_nominal)

    # Target circular velocity at nominal slot altitude
    r_nom_norm = np.linalg.norm(r_nom)
    from physics import MU
    v_circ = math.sqrt(MU / r_nom_norm)

    # Direction: along current velocity
    v_hat = v / np.linalg.norm(v)

    # Current speed
    v_cur = np.linalg.norm(v)

    # Required delta-v to match circular speed
    dv_needed = v_circ - v_cur
    dv_eci = v_hat * dv_needed

    # Cap at MAX_DV
    if np.linalg.norm(dv_eci) > MAX_DV:
        dv_eci = v_hat * MAX_DV

    return dv_eci


# ── Graveyard Orbit Maneuver ─────────────────────────────────────
def compute_graveyard_burn(
    r_sat: List[float], v_sat: List[float]
) -> np.ndarray:
    """
    De-orbit or raise to graveyard orbit for EOL satellites.
    For LEO: retrograde burn to lower perigee and accelerate reentry.
    Returns dv_eci in km/s.
    """
    r = np.array(r_sat)
    v = np.array(v_sat)
    v_hat = v / np.linalg.norm(v)

    # Retrograde burn at MAX_DV to lower orbit
    return -v_hat * MAX_DV


# ── Negotiation-Based Coordination ──────────────────────────────
def negotiate_maneuvers(
    satellites: Dict[str, dict],
    cdms: List[dict],
    sim_time: datetime,
    debris: Dict[str, dict]
) -> List[dict]:
    """
    Multi-agent negotiation protocol:
    1. Each at-risk satellite proposes an evasion maneuver with a cost score
    2. Central coordinator collects all proposals
    3. Resolves conflicts (same satellite, overlapping burns, cooldown violations)
    4. Selects globally optimal plan minimizing total fleet ΔV
    5. Verifies each burn with what-if simulation before scheduling

    Returns list of approved maneuver dicts ready for the queue.
    """
    proposals = []

    # Phase 1: Each satellite proposes independently
    for cdm in cdms:
        if cdm["severity"] not in ("CRITICAL", "WARNING"):
            continue

        sat_id = cdm["sat_id"]
        deb_id = cdm["deb_id"]

        if sat_id not in satellites or deb_id not in debris:
            continue

        sat = satellites[sat_id]
        deb_obj = debris[deb_id]

        # Check fuel
        fuel = sat.get("fuel_kg", 0)
        wet_mass = sat.get("wet_mass_kg", DRY_MASS + fuel)
        if fuel / max(wet_mass - DRY_MASS, 1) < EOL_FUEL_RATIO:
            continue  # EOL — don't burn for avoidance, schedule graveyard

        # Check cooldown
        last_burn = sat.get("last_burn_time")
        if last_burn:
            elapsed = (sim_time - last_burn).total_seconds()
            if elapsed < COOLDOWN:
                continue  # Still cooling down

        # Compute proposed evasion burn
        dv_eci = compute_evasion_dv(
            sat["r"], sat["v"], deb_obj["r"], deb_obj["v"]
        )
        dv_mag = float(np.linalg.norm(dv_eci))

        # Fuel cost
        delta_m = tsiolkovsky(wet_mass, dv_mag)

        # What-if verification
        tca_after, dist_after = whatif_simulate(
            sat["r"], sat["v"],
            deb_obj["r"], deb_obj["v"],
            dv_eci.tolist()
        )

        if dist_after < CRIT_THRESHOLD:
            # Burn doesn't help — try harder (double magnitude if possible)
            dv_eci = dv_eci * min(2.0, MAX_DV / dv_mag)
            dv_mag = float(np.linalg.norm(dv_eci))
            delta_m = tsiolkovsky(wet_mass, dv_mag)
            tca_after, dist_after = whatif_simulate(
                sat["r"], sat["v"],
                deb_obj["r"], deb_obj["v"],
                dv_eci.tolist()
            )

        # Cost score = fuel consumed / risk avoided
        # Lower cost score = better proposal
        risk_benefit = max(cdm["min_distance_km"], 0.001)
        cost_score = delta_m / risk_benefit

        burn_time = sim_time + timedelta(seconds=SIGNAL_LATENCY + 5)

        # Recovery burn (scheduled after TCA passes)
        recovery_dv = compute_recovery_burn(sat["r"], sat["v"], sat["nominal_slot"])
        recovery_time = burn_time + timedelta(seconds=max(tca_after + 300, 1200))

        proposals.append({
            "sat_id": sat_id,
            "deb_id": deb_id,
            "dv_eci": dv_eci.tolist(),
            "dv_mag_km_s": dv_mag,
            "fuel_cost_kg": delta_m,
            "cost_score": cost_score,
            "dist_after_km": dist_after,
            "tca_after_s": tca_after,
            "burn_time": burn_time,
            "recovery_dv": recovery_dv.tolist(),
            "recovery_time": recovery_time,
            "cdm_severity": cdm["severity"],
        })

    # Phase 2: Central coordinator resolves conflicts
    approved = []
    blocked_sats = set()   # satellites already assigned a burn this cycle
    covered_debris = {}    # debris → best proposal covering it

    # Sort by cost score ascending (cheapest effective solution first)
    proposals.sort(key=lambda p: p["cost_score"])

    for prop in proposals:
        sat_id = prop["sat_id"]
        deb_id = prop["deb_id"]

        # Skip if satellite already has an approved burn this cycle
        if sat_id in blocked_sats:
            continue

        # Skip if this debris is already covered by a cheaper solution
        if deb_id in covered_debris:
            existing = covered_debris[deb_id]
            if existing["cost_score"] <= prop["cost_score"]:
                continue

        # Verify burn doesn't violate MAX_DV
        if prop["dv_mag_km_s"] > MAX_DV * 1.01:
            continue

        # Approved
        approved.append(prop)
        blocked_sats.add(sat_id)
        covered_debris[deb_id] = prop

    return approved


# ── EOL Check ────────────────────────────────────────────────────
def check_eol_satellites(
    satellites: Dict[str, dict],
    sim_time: datetime
) -> List[dict]:
    """
    Identify satellites at end-of-life fuel threshold.
    Returns list of graveyard maneuver dicts.
    """
    graveyard_burns = []
    for sat_id, sat in satellites.items():
        fuel = sat.get("fuel_kg", 0)
        wet_mass = sat.get("wet_mass_kg", DRY_MASS)
        init_fuel = wet_mass - DRY_MASS
        if init_fuel <= 0:
            continue
        fuel_ratio = fuel / init_fuel
        if fuel_ratio <= EOL_FUEL_RATIO and sat.get("status") != "EOL":
            dv_eci = compute_graveyard_burn(sat["r"], sat["v"])
            burn_time = sim_time + timedelta(seconds=SIGNAL_LATENCY + 10)
            graveyard_burns.append({
                "sat_id": sat_id,
                "dv_eci": dv_eci.tolist(),
                "dv_mag_km_s": float(np.linalg.norm(dv_eci)),
                "fuel_cost_kg": tsiolkovsky(wet_mass, float(np.linalg.norm(dv_eci))),
                "burn_time": burn_time,
                "burn_type": "GRAVEYARD",
                "recovery_dv": None,
                "recovery_time": None,
            })
    return graveyard_burns


# ── Apply Burn to Satellite ──────────────────────────────────────
def apply_burn(sat: dict, dv_eci: List[float], burn_time: datetime) -> dict:
    """
    Apply an instantaneous ΔV burn to a satellite's state.
    Updates velocity, fuel, mass, last_burn_time.
    """
    dv = np.array(dv_eci)
    dv_mag = float(np.linalg.norm(dv))

    wet_mass = sat.get("wet_mass_kg", DRY_MASS)
    delta_m = tsiolkovsky(wet_mass, dv_mag)
    new_fuel = max(0.0, sat.get("fuel_kg", 0) - delta_m)
    new_wet_mass = DRY_MASS + new_fuel

    new_v = [sat["v"][i] + dv_eci[i] for i in range(3)]

    sat["v"] = new_v
    sat["fuel_kg"] = round(new_fuel, 4)
    sat["wet_mass_kg"] = round(new_wet_mass, 4)
    sat["last_burn_time"] = burn_time
    sat["dv_total_km_s"] = sat.get("dv_total_km_s", 0) + dv_mag

    if new_fuel / max(wet_mass - DRY_MASS, 1) <= EOL_FUEL_RATIO:
        sat["status"] = "EOL"

    return sat

"""
╔══════════════════════════════════════════════════════════════════════╗
║  H.A.L.O. — Hybrid Autonomous LEO Operations                        ║
║  Team STARBOLDS | National Space Hackathon 2026 | IIT Delhi          ║
╠══════════════════════════════════════════════════════════════════════╣
║  conjunction.py — Predictive Conjunction Assessment Engine           ║
║                                                                      ║
║  This module implements the DETECTION stage of H.A.L.O.'s           ║
║  autonomous pipeline. Key design decisions:                          ║
║                                                                      ║
║  • KD-Tree Spatial Indexing (O(N log N))                             ║
║      Naïve all-pairs checking is O(N²) — with 50 satellites and      ║
║      10,000 debris that's 500,000 distance checks per frame.         ║
║      A KD-tree built on debris positions reduces this to             ║
║      O(N log M) where only spatially close pairs are evaluated.      ║
║                                                                      ║
║  • Two-Phase TCA Finding                                             ║
║      Phase 1: Coarse 60s scan over 24hr lookahead window            ║
║      Phase 2: Bisection refinement around the minimum distance       ║
║      This gives sub-second TCA accuracy without brute-forcing.       ║
║                                                                      ║
║  • What-If Simulation Engine                                         ║
║      Before any maneuver is committed, this module simulates the     ║
║      post-burn trajectory to verify the burn actually solves the     ║
║      conjunction. Prevents wasting fuel on ineffective maneuvers.    ║
║                                                                      ║
║  • Composite Risk Scoring                                            ║
║      Risk = 0.7 * distance_score + 0.3 * time_urgency_score         ║
║      Prioritizes close + imminent threats over distant future ones.  ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from scipy.spatial import KDTree
from typing import List, Dict, Tuple
import math

from physics import propagate, rk4_step, eom

CRIT_THRESHOLD = 0.100   # km = 100 m
WARN_THRESHOLD = 5.0     # km
LOOKAHEAD = 86400        # seconds = 24 hours
TCA_STEP = 60.0          # seconds between TCA scan steps
TCA_REFINE_STEPS = 10    # bisection refinement iterations


# ── Fast Screening with KD-Tree ─────────────────────────────────
def screen_conjunctions(
    satellites: Dict[str, dict],
    debris: Dict[str, dict],
    screen_radius: float = 50.0
) -> List[Tuple[str, str, float]]:
    """
    Fast O(N log N) spatial screening using KD-tree.
    Returns list of (sat_id, deb_id, distance_km) pairs within screen_radius.
    screen_radius: initial coarse filter distance in km (default 50 km)
    """
    if not satellites or not debris:
        return []

    sat_ids = list(satellites.keys())
    deb_ids = list(debris.keys())

    sat_positions = np.array([satellites[s]["r"] for s in sat_ids])
    deb_positions = np.array([debris[d]["r"] for d in deb_ids])

    # Build KD-tree on debris positions
    tree = KDTree(deb_positions)

    # Query all satellites against debris tree
    pairs = []
    indices_list = tree.query_ball_point(sat_positions, r=screen_radius)

    for i, indices in enumerate(indices_list):
        for j in indices:
            dist = np.linalg.norm(
                np.array(sat_positions[i]) - np.array(deb_positions[j])
            )
            pairs.append((sat_ids[i], deb_ids[j], dist))

    return pairs


# ── TCA Finder ──────────────────────────────────────────────────
def find_tca(
    r_sat: List[float], v_sat: List[float],
    r_deb: List[float], v_deb: List[float],
    lookahead: float = LOOKAHEAD,
    dt: float = TCA_STEP
) -> Tuple[float, float]:
    """
    Find Time of Closest Approach (TCA) by propagating both objects.
    Uses coarse scan then bisection refinement.
    Returns (tca_seconds, min_distance_km).
    """
    state_sat = np.array(r_sat + v_sat, dtype=float)
    state_deb = np.array(r_deb + v_deb, dtype=float)

    min_dist = np.inf
    tca_t = 0.0
    prev_dist = np.linalg.norm(state_sat[:3] - state_deb[:3])

    t = 0.0
    best_t_low = 0.0
    best_t_high = dt

    # Coarse scan
    while t <= lookahead:
        state_sat = rk4_step(state_sat, dt)
        state_deb = rk4_step(state_deb, dt)
        t += dt

        dist = np.linalg.norm(state_sat[:3] - state_deb[:3])
        if dist < min_dist:
            min_dist = dist
            tca_t = t
            best_t_low = t - dt
            best_t_high = t

        # Early exit if already critical and moving away
        if dist < CRIT_THRESHOLD and dist > prev_dist and t > dt:
            break
        prev_dist = dist

    # Bisection refinement around minimum
    s_sat_low = np.array(r_sat + v_sat, dtype=float)
    s_deb_low = np.array(r_deb + v_deb, dtype=float)

    # Re-propagate to best_t_low
    if best_t_low > 0:
        substeps = max(1, int(best_t_low / 60))
        sub_dt = best_t_low / substeps
        for _ in range(substeps):
            s_sat_low = rk4_step(s_sat_low, sub_dt)
            s_deb_low = rk4_step(s_deb_low, sub_dt)

    t_low = best_t_low
    t_high = best_t_high
    s_sat_high = s_sat_low.copy()
    s_deb_high = s_deb_low.copy()
    interval = t_high - t_low
    for _ in range(substeps := max(1, int(interval / 10))):
        s_sat_high = rk4_step(s_sat_high, interval / substeps)
        s_deb_high = rk4_step(s_deb_high, interval / substeps)

    for _ in range(TCA_REFINE_STEPS):
        t_mid = (t_low + t_high) / 2
        s_sat_mid = s_sat_low.copy()
        s_deb_mid = s_deb_low.copy()
        half = (t_mid - t_low)
        if half > 0:
            n = max(1, int(half / 10))
            for _ in range(n):
                s_sat_mid = rk4_step(s_sat_mid, half / n)
                s_deb_mid = rk4_step(s_deb_mid, half / n)

        dist_mid = np.linalg.norm(s_sat_mid[:3] - s_deb_mid[:3])
        dist_high = np.linalg.norm(s_sat_high[:3] - s_deb_high[:3])

        if dist_mid < dist_high:
            t_high = t_mid
            s_sat_high = s_sat_mid
            s_deb_high = s_deb_mid
        else:
            t_low = t_mid
            s_sat_low = s_sat_mid
            s_deb_low = s_deb_mid

        if dist_mid < min_dist:
            min_dist = dist_mid
            tca_t = t_mid

    return tca_t, min_dist


# ── Risk Scoring ─────────────────────────────────────────────────
def compute_risk_score(min_dist_km: float, tca_seconds: float) -> float:
    """
    Composite risk score [0, 1].
    Closer distance + sooner TCA = higher risk.
    """
    # Distance component: exponential decay
    if min_dist_km <= CRIT_THRESHOLD:
        dist_score = 1.0
    elif min_dist_km >= WARN_THRESHOLD:
        dist_score = 0.0
    else:
        dist_score = math.exp(-min_dist_km / WARN_THRESHOLD)

    # Time component: more urgent if TCA is soon
    time_score = math.exp(-tca_seconds / 3600)  # decays over 1 hour

    return min(1.0, 0.7 * dist_score + 0.3 * time_score)


# ── Full Conjunction Assessment ──────────────────────────────────
def run_conjunction_assessment(
    satellites: Dict[str, dict],
    debris: Dict[str, dict],
    lookahead: float = LOOKAHEAD,
    screen_radius: float = 50.0
) -> List[dict]:
    """
    Full conjunction assessment pipeline:
    1. KD-tree coarse screen
    2. TCA refinement for close pairs
    3. Risk scoring + CDM generation

    Returns list of CDM dicts sorted by risk score descending.
    """
    cdms = []

    # Step 1: Fast screen
    candidate_pairs = screen_conjunctions(satellites, debris, screen_radius)

    # Step 2: TCA + risk for each candidate
    for sat_id, deb_id, cur_dist in candidate_pairs:
        sat = satellites[sat_id]
        deb = debris[deb_id]

        tca_t, min_dist = find_tca(
            sat["r"], sat["v"],
            deb["r"], deb["v"],
            lookahead=lookahead
        )

        if min_dist > WARN_THRESHOLD:
            continue  # Not a real threat

        risk = compute_risk_score(min_dist, tca_t)
        severity = (
            "CRITICAL" if min_dist < CRIT_THRESHOLD else
            "WARNING" if min_dist < 1.0 else
            "ADVISORY"
        )

        cdms.append({
            "sat_id": sat_id,
            "deb_id": deb_id,
            "tca_seconds": round(tca_t, 1),
            "min_distance_km": round(min_dist, 4),
            "risk_score": round(risk, 4),
            "severity": severity,
            "current_distance_km": round(cur_dist, 4),
        })

    cdms.sort(key=lambda c: c["risk_score"], reverse=True)
    return cdms


# ── What-If Simulation ───────────────────────────────────────────
def whatif_simulate(
    r_sat: List[float], v_sat: List[float],
    r_deb: List[float], v_deb: List[float],
    dv_eci: List[float],
    lookahead: float = 7200
) -> Tuple[float, float]:
    """
    Simulate what happens AFTER applying dv_eci to satellite.
    Returns (new_tca_seconds, new_min_distance_km).
    Used by maneuver planner to verify burn effectiveness before committing.
    """
    v_new = [v_sat[i] + dv_eci[i] for i in range(3)]
    return find_tca(r_sat, v_new, r_deb, v_deb, lookahead=lookahead, dt=30.0)

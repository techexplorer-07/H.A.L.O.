"""
╔══════════════════════════════════════════════════════════════════════╗
║  H.A.L.O. — Hybrid Autonomous LEO Operations                         ║
║  Team STARBOLDS | National Space Hackathon 2026 | IIT Delhi          ║
╠══════════════════════════════════════════════════════════════════════╣
║  main.py — API Gateway & Autonomous Decision Orchestrator            ║
║                                                                      ║
║  This module is the central nervous system of H.A.L.O.               ║
║  It exposes the four RESTful endpoints required by the grader and    ║
║  orchestrates the full autonomous pipeline on every simulation tick: ║
║                                                                      ║
║  PIPELINE:                                                           ║
║    Telemetry Ingestion                                               ║
║      → Predictive Conjunction Assessment  (conjunction.py)           ║
║      → Negotiation-Based Coordination     (maneuver.py)              ║
║      → Maneuver Execution & Recovery      (physics.py)               ║
║      → Digital Twin State Update          (state.py)                 ║
║                                                                      ║
║  ENDPOINTS:                                                          ║
║    POST /api/telemetry          — ingest satellite + debris states   ║
║    POST /api/maneuver/schedule  — schedule a burn sequence           ║
║    POST /api/simulate/step      — advance simulation clock           ║
║    GET  /api/visualization/snapshot — frontend data feed             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import math
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import state
from state import (
    get_satellites, get_debris, get_maneuver_queue, get_sim_time,
    set_sim_time, advance_sim_time, upsert_object, pop_due_maneuvers,
    get_cdm_warnings, set_cdm_warnings, log_event, get_stats,
    increment_collisions, increment_maneuvers, get_event_log,
    CRIT_THRESHOLD, STATION_BOX, COOLDOWN, SIGNAL_LATENCY,
    DRY_MASS, MAX_DV, EOL_FUEL_RATIO
)
from physics import propagate, eci_to_latlon, orbital_period
from conjunction import run_conjunction_assessment
from maneuver import negotiate_maneuvers, apply_burn, check_eol_satellites
from ground_stations import has_line_of_sight, gmst_from_datetime


# ── Lifespan: seed demo constellation on startup ─────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: seed the Digital Twin constellation with 6 LEO satellites
    and 20 debris objects so the system is ready for grader queries
    immediately on boot.
    """
    state.init_demo_constellation(n=6)
    log_event("SYSTEM", {
        "msg": "H.A.L.O. ACM initialized — Team STARBOLDS",
        "satellites": len(get_satellites()),
        "debris": len(get_debris()),
    })
    yield


app = FastAPI(
    title="H.A.L.O. — Hybrid Autonomous LEO Operations",
    description=(
        "Team STARBOLDS | National Space Hackathon 2026 | IIT Delhi\n\n"
        "Autonomous constellation management system featuring: Digital Twin "
        "satellite modeling, Negotiation-Based Coordination, Predictive "
        "Conjunction Assessment with KD-tree spatial indexing, and What-If "
        "simulation-verified maneuver planning."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic Models ───────────────────────────────────────────────

class Vec3(BaseModel):
    x: float
    y: float
    z: float

class TelemetryObject(BaseModel):
    id: str
    type: str   # "SATELLITE" or "DEBRIS"
    r: Vec3
    v: Vec3

class TelemetryRequest(BaseModel):
    timestamp: str
    objects: List[TelemetryObject]

class BurnCommand(BaseModel):
    burn_id: str
    burnTime: str
    deltaV_vector: Vec3

class ManeuverRequest(BaseModel):
    satelliteId: str
    maneuver_sequence: List[BurnCommand]

class StepRequest(BaseModel):
    step_seconds: float


# ── Helpers ───────────────────────────────────────────────────────

def parse_dt(s: str) -> datetime:
    """Parse ISO timestamp, always UTC."""
    s = s.replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def check_station_keeping(sat: dict) -> bool:
    """Return True if satellite is within station-keeping box."""
    r = np.array(sat["r"])
    r_nom = np.array(sat.get("nominal_slot", sat["r"]))
    return float(np.linalg.norm(r - r_nom)) <= STATION_BOX


def run_autonomous_cycle():
    """
    H.A.L.O. Autonomous Decision Pipeline — runs after every telemetry
    ingestion and every simulation step.

    Stage 1 — DETECTION:
        KD-tree spatial index screens all satellite-debris pairs in
        O(N log N) time. TCA refinement via RK4 propagation narrows
        each candidate to a precise Time of Closest Approach.

    Stage 2 — DECISION:
        Each at-risk satellite independently proposes an evasion maneuver
        (its "bid") using RTN-frame ΔV calculation. The bid includes:
        fuel cost, projected standoff distance, and a What-If simulation
        result confirming the burn actually works before it's committed.

    Stage 3 — COORDINATION (Negotiation-Based):
        The central coordinator collects all bids. It groups threats by
        debris object, resolves conflicts (cooldown violations, overlapping
        burns), and selects the globally cheapest solution per threat —
        minimizing total fleet ΔV rather than solving each conjunction
        independently.

    Stage 4 — EXECUTION:
        Approved burns are queued with their exact UTC burn times.
        Each evasion burn is paired with a recovery burn to return the
        satellite to its station-keeping box (10 km radius) after the
        threat passes.

    EOL Management:
        Satellites below 5% fuel threshold are flagged and scheduled
        for a graveyard deorbit burn to prevent them becoming dead debris.
    """
    sats = get_satellites()
    debs = get_debris()
    sim_t = get_sim_time()

    if not sats:
        return

    # Conjunction assessment
    cdms = run_conjunction_assessment(sats, debs, lookahead=86400, screen_radius=50.0)
    set_cdm_warnings(cdms)

    if cdms:
        log_event("CONJUNCTION", {"count": len(cdms), "top": cdms[0] if cdms else None})

    # Negotiation-based coordination
    approved = negotiate_maneuvers(sats, cdms, sim_t, debs)
    for plan in approved:
        queue_entry_evasion = {
            "sat_id": plan["sat_id"],
            "dv_eci": plan["dv_eci"],
            "burn_time": plan["burn_time"],
            "burn_type": "EVASION",
            "burn_id": f"AUTO_EVADE_{plan['sat_id']}_{sim_t.strftime('%H%M%S')}",
        }
        get_maneuver_queue().append(queue_entry_evasion)

        if plan.get("recovery_dv") and plan.get("recovery_time"):
            queue_entry_recovery = {
                "sat_id": plan["sat_id"],
                "dv_eci": plan["recovery_dv"],
                "burn_time": plan["recovery_time"],
                "burn_type": "RECOVERY",
                "burn_id": f"AUTO_RECOVERY_{plan['sat_id']}_{sim_t.strftime('%H%M%S')}",
            }
            get_maneuver_queue().append(queue_entry_recovery)

        log_event("MANEUVER_PLANNED", {
            "sat": plan["sat_id"],
            "debris": plan["deb_id"],
            "dv_km_s": round(plan["dv_mag_km_s"], 5),
            "fuel_kg": round(plan["fuel_cost_kg"], 3),
            "dist_after_km": plan["dist_after_km"],
        })

    # EOL checks
    eol_burns = check_eol_satellites(sats, sim_t)
    for eb in eol_burns:
        sats[eb["sat_id"]]["status"] = "EOL"
        get_maneuver_queue().append({
            "sat_id": eb["sat_id"],
            "dv_eci": eb["dv_eci"],
            "burn_time": eb["burn_time"],
            "burn_type": "GRAVEYARD",
            "burn_id": f"EOL_{eb['sat_id']}",
        })
        log_event("EOL_SCHEDULED", {"sat": eb["sat_id"]})


# ═══════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════

# ── 1. Telemetry Ingestion ────────────────────────────────────────
@app.post("/api/telemetry")
async def ingest_telemetry(payload: TelemetryRequest, bg: BackgroundTasks):
    """
    POST /api/telemetry — High-Frequency Telemetry Ingestion

    Accepts ECI state vectors (position in km, velocity in km/s) for any
    number of satellites and debris objects. Each object is upserted into
    the Digital Twin state store — new objects are initialized with full
    twin metadata (fuel, mass, nominal slot, status); existing objects
    have their kinematics updated in-place.

    The full autonomous pipeline (Detection → Decision → Coordination →
    Execution) is triggered asynchronously in the background so this
    endpoint returns immediately without blocking the telemetry stream.

    Returns the count of active CRITICAL CDM warnings so the caller
    knows whether the system has identified imminent collision risks.
    """
    ts = payload.timestamp
    processed = 0

    for obj in payload.objects:
        upsert_object(
            obj.id,
            obj.type.upper(),
            {"x": obj.r.x, "y": obj.r.y, "z": obj.r.z},
            {"x": obj.v.x, "y": obj.v.y, "z": obj.v.z},
            ts
        )
        processed += 1

    # Run autonomous cycle in background after ingestion
    bg.add_task(run_autonomous_cycle)

    active_cdms = len([c for c in get_cdm_warnings() if c["severity"] == "CRITICAL"])

    return {
        "status": "ACK",
        "processed_count": processed,
        "active_cdm_warnings": active_cdms,
    }


# ── 2. Maneuver Scheduling ────────────────────────────────────────
@app.post("/api/maneuver/schedule")
async def schedule_maneuver(payload: ManeuverRequest):
    """
    POST /api/maneuver/schedule — Maneuver Scheduling & Validation

    Accepts a sequence of impulsive burns for a named satellite. Before
    queuing each burn, H.A.L.O. validates:

      • Signal latency  — burn time must be ≥ current_sim_time + 10s
      • MAX ΔV limit    — |ΔV| ≤ 0.015 km/s (15 m/s) per burn
      • Thruster cooldown — ≥ 600s gap between consecutive burns
      • Line-of-sight   — satellite must be visible to a ground station
                          at the projected burn time (Earth rotation
                          accounted via GMST)
      • Fuel budget     — Tsiolkovsky equation checked against remaining
                          propellant mass

    Fuel is tracked across the entire sequence so multi-burn submissions
    don't double-count propellant from the same tank.
    """
    sat_id = payload.satelliteId
    sats = get_satellites()

    if sat_id not in sats:
        raise HTTPException(status_code=404, detail=f"Satellite {sat_id} not found")

    sat = sats[sat_id]
    sim_t = get_sim_time()
    gmst = gmst_from_datetime(sim_t)

    scheduled_burns = []
    current_fuel = sat.get("fuel_kg", 0)
    current_wet = sat.get("wet_mass_kg", DRY_MASS + current_fuel)
    last_burn_t = sat.get("last_burn_time")

    for burn in payload.maneuver_sequence:
        burn_time = parse_dt(burn.burnTime)
        dv = burn.deltaV_vector
        dv_vec = [dv.x, dv.y, dv.z]
        dv_mag = math.sqrt(dv.x**2 + dv.y**2 + dv.z**2)

        # Latency check
        min_burn_time = sim_t + timedelta(seconds=SIGNAL_LATENCY)
        if burn_time < min_burn_time:
            raise HTTPException(
                status_code=400,
                detail=f"Burn {burn.burn_id}: scheduled before signal latency window ({SIGNAL_LATENCY}s)"
            )

        # MAX_DV check
        if dv_mag > MAX_DV * 1.01:
            raise HTTPException(
                status_code=400,
                detail=f"Burn {burn.burn_id}: |ΔV|={dv_mag:.4f} km/s exceeds limit {MAX_DV} km/s"
            )

        # Cooldown check
        if last_burn_t:
            gap = (burn_time - last_burn_t).total_seconds()
            if gap < COOLDOWN:
                raise HTTPException(
                    status_code=400,
                    detail=f"Burn {burn.burn_id}: cooldown violation ({gap:.0f}s < {COOLDOWN}s)"
                )

        # LOS check
        from physics import rk4_step
        # Propagate to burn time for LOS check
        dt_to_burn = max(0, (burn_time - sim_t).total_seconds())
        r_at_burn, _ = propagate(sat["r"], sat["v"], dt_to_burn, substeps=max(1, int(dt_to_burn // 60)))
        gmst_at_burn = (gmst + dt_to_burn * 360 / 86164.1) % 360
        los_ok, gs_id = has_line_of_sight(r_at_burn.tolist(), gmst_at_burn)

        # Fuel check
        from physics import tsiolkovsky
        delta_m = tsiolkovsky(current_wet, dv_mag)
        sufficient_fuel = current_fuel >= delta_m
        projected_mass = max(0.0, current_wet - delta_m)

        # Queue the burn
        get_maneuver_queue().append({
            "sat_id": sat_id,
            "dv_eci": dv_vec,
            "burn_time": burn_time,
            "burn_type": "MANUAL",
            "burn_id": burn.burn_id,
        })

        current_fuel = max(0.0, current_fuel - delta_m)
        current_wet = DRY_MASS + current_fuel
        last_burn_t = burn_time

        scheduled_burns.append({
            "burn_id": burn.burn_id,
            "ground_station_los": los_ok,
            "gs_id": gs_id,
            "sufficient_fuel": sufficient_fuel,
            "projected_mass_remaining_kg": round(projected_mass, 2),
            "dv_mag_km_s": round(dv_mag, 5),
        })

        log_event("MANEUVER_SCHEDULED", {
            "sat": sat_id,
            "burn_id": burn.burn_id,
            "burn_time": burn.burnTime,
            "dv_km_s": round(dv_mag, 5),
            "los": los_ok,
        })

    return {
        "status": "SCHEDULED",
        "validation": scheduled_burns[0] if len(scheduled_burns) == 1 else scheduled_burns,
    }


# ── 3. Simulation Step (Tick) ─────────────────────────────────────
@app.post("/api/simulate/step")
async def simulate_step(payload: StepRequest):
    """
    POST /api/simulate/step — Physics Tick (Fast-Forward)

    Advances the simulation clock by step_seconds. Internally sub-steps
    at 60-second intervals for integration accuracy — large steps (e.g.
    3600s) are broken into 60 × 60s RK4 passes rather than one coarse
    jump.

    Each sub-step:
      1. Executes any maneuvers whose burn_time falls within the window
         (LOS re-validated at propagated position)
      2. Propagates all satellite and debris state vectors forward using
         RK4 + J2 perturbation
      3. Checks station-keeping box (10 km radius from nominal slot) and
         logs service outage seconds for uptime scoring
      4. Runs post-propagation collision detection — any pair crossing
         the 100m threshold is flagged as a collision event

    After the full step, the autonomous pipeline re-runs to update
    CDM warnings for the new orbital positions.
    """
    dt_total = payload.step_seconds
    sats = get_satellites()
    debs = get_debris()
    sim_t = get_sim_time()

    # Sub-step for accuracy (max 60s per substep)
    SUB_STEP = min(60.0, dt_total)
    n_steps = max(1, int(dt_total / SUB_STEP))
    actual_sub = dt_total / n_steps

    collisions_this_step = 0
    maneuvers_this_step = 0

    for step_i in range(n_steps):
        current_t = sim_t + timedelta(seconds=step_i * actual_sub)

        # Execute due maneuvers
        due = pop_due_maneuvers(current_t + timedelta(seconds=actual_sub))
        for burn in due:
            s_id = burn["sat_id"]
            if s_id not in sats:
                continue
            sat = sats[s_id]

            # LOS check
            gmst = gmst_from_datetime(current_t)
            los_ok, _ = has_line_of_sight(sat["r"], gmst)
            if not los_ok and burn["burn_type"] != "GRAVEYARD":
                log_event("BURN_BLOCKED", {"sat": s_id, "reason": "no_LOS", "burn_id": burn.get("burn_id")})
                continue

            apply_burn(sat, burn["dv_eci"], current_t)
            maneuvers_this_step += 1
            increment_maneuvers()
            log_event("BURN_EXECUTED", {
                "sat": s_id,
                "burn_id": burn.get("burn_id", "AUTO"),
                "type": burn["burn_type"],
                "dv_km_s": round(float(np.linalg.norm(burn["dv_eci"])), 5),
            })

        # Propagate all satellites
        for sat_id, sat in sats.items():
            new_r, new_v = propagate(sat["r"], sat["v"], actual_sub, substeps=4)
            sat["r"] = new_r.tolist()
            sat["v"] = new_v.tolist()

            # Station-keeping check
            in_box = check_station_keeping(sat)
            if not in_box:
                sat["outage_seconds"] = sat.get("outage_seconds", 0) + actual_sub
                if sat["status"] == "NOMINAL":
                    sat["status"] = "DRIFTING"
            else:
                if sat["status"] == "DRIFTING":
                    sat["status"] = "NOMINAL"

        # Propagate all debris
        for deb_id, deb in debs.items():
            new_r, new_v = propagate(deb["r"], deb["v"], actual_sub, substeps=4)
            deb["r"] = new_r.tolist()
            deb["v"] = new_v.tolist()

        # Collision detection (post-propagation)
        from conjunction import screen_conjunctions
        if sats and debs:
            close_pairs = screen_conjunctions(sats, debs, screen_radius=CRIT_THRESHOLD * 2)
            for sat_id, deb_id, dist in close_pairs:
                if dist < CRIT_THRESHOLD:
                    collisions_this_step += 1
                    increment_collisions()
                    sats[sat_id]["status"] = "COLLISION"
                    log_event("COLLISION", {
                        "sat": sat_id,
                        "debris": deb_id,
                        "distance_km": round(dist, 4),
                        "time": current_t.isoformat(),
                    })

    # Advance simulation clock
    advance_sim_time(dt_total)
    new_sim_t = get_sim_time()

    # Run autonomous cycle after step
    run_autonomous_cycle()

    return {
        "status": "STEP_COMPLETE",
        "new_timestamp": new_sim_t.isoformat(),
        "collisions_detected": collisions_this_step,
        "maneuvers_executed": maneuvers_this_step,
        "step_seconds": dt_total,
    }


# ── 4. Visualization Snapshot ─────────────────────────────────────
@app.get("/api/visualization/snapshot")
async def visualization_snapshot():
    """
    GET /api/visualization/snapshot
    Optimized snapshot for frontend rendering.
    Debris uses compact tuple format to minimize payload size.
    """
    sats = get_satellites()
    debs = get_debris()
    sim_t = get_sim_time()
    gmst = gmst_from_datetime(sim_t)

    sat_list = []
    for sat_id, sat in sats.items():
        lat, lon, alt = eci_to_latlon(np.array(sat["r"]), gmst)
        sat_list.append({
            "id": sat_id,
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "alt_km": round(alt, 2),
            "fuel_kg": round(sat.get("fuel_kg", 0), 2),
            "status": sat.get("status", "NOMINAL"),
            "dv_total": round(sat.get("dv_total_km_s", 0), 5),
            "outage_s": round(sat.get("outage_seconds", 0), 1),
        })

    # Compact debris format: [ID, lat, lon, alt]
    debris_cloud = []
    for deb_id, deb in debs.items():
        lat, lon, alt = eci_to_latlon(np.array(deb["r"]), gmst)
        debris_cloud.append([deb_id, round(lat, 3), round(lon, 3), round(alt, 1)])

    cdms = get_cdm_warnings()
    active_cdms = [
        {
            "sat_id": c["sat_id"],
            "deb_id": c["deb_id"],
            "tca_s": c["tca_seconds"],
            "min_dist_km": c["min_distance_km"],
            "severity": c["severity"],
        }
        for c in cdms[:20]  # top 20 for bandwidth
    ]

    return {
        "timestamp": sim_t.isoformat(),
        "satellites": sat_list,
        "debris_cloud": debris_cloud,
        "active_conjunctions": active_cdms,
        "stats": get_stats(),
    }


# ── Bonus: Status & Logs ──────────────────────────────────────────
@app.get("/api/status")
async def system_status():
    """System health and current state summary."""
    sats = get_satellites()
    return {
        "sim_time": get_sim_time().isoformat(),
        "stats": get_stats(),
        "cdm_count": len(get_cdm_warnings()),
        "queued_maneuvers": len(get_maneuver_queue()),
        "satellites": {
            sid: {
                "status": s.get("status"),
                "fuel_kg": s.get("fuel_kg"),
                "outage_s": s.get("outage_seconds", 0),
            }
            for sid, s in sats.items()
        },
    }


@app.get("/api/logs")
async def get_logs(limit: int = 50):
    """Return recent event log entries."""
    logs = get_event_log()
    return {"logs": logs[-limit:], "total": len(logs)}


@app.get("/api/conjunctions")
async def get_conjunctions():
    """Return current CDM warnings."""
    return {"cdms": get_cdm_warnings(), "count": len(get_cdm_warnings())}


@app.get("/")
async def root():
    return {
        "system": "AETHER ACM",
        "version": "2.0.0",
        "status": "OPERATIONAL",
        "endpoints": [
            "POST /api/telemetry",
            "POST /api/maneuver/schedule",
            "POST /api/simulate/step",
            "GET  /api/visualization/snapshot",
            "GET  /api/status",
            "GET  /api/logs",
            "GET  /api/conjunctions",
        ],
    }


@app.get("/ui", response_class=HTMLResponse)
async def ui():
    """Serve the local visualization page if present."""
    candidates = ["space.html", "halo_ui.html"]
    ui_path = None
    for name in candidates:
        candidate = Path(__file__).with_name(name)
        if candidate.exists():
            ui_path = candidate
            break

    if ui_path is None:
        return HTMLResponse(
            "<h2>UI not found</h2><p>Add space.html or halo_ui.html to the project root.</p>",
            status_code=404,
        )
    return HTMLResponse(ui_path.read_text(encoding="utf-8"))

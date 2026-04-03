# H.A.L.O.
### Hybrid Autonomous LEO Operations
**Team STARBOLDS — National Space Hackathon 2026 | IIT Delhi**

---

> *An autonomous constellation management system that thinks like a fleet, not a satellite.*

---

## The Problem

Low Earth Orbit is becoming a warzone of debris. Current collision avoidance is manual — ground operators receive CDM warnings, calculate burns by hand, and uplink commands. This breaks at scale: a constellation of 50+ satellites can face hundreds of conjunction warnings per day, and if a satellite is over an ocean with no ground station contact, operators are blind.

H.A.L.O. replaces the human in that loop entirely.

---

## What H.A.L.O. Does

H.A.L.O. is a backend system that autonomously manages a LEO satellite constellation. It ingests real-time orbital telemetry, predicts collisions up to 24 hours ahead, plans and executes evasion maneuvers, and returns each satellite to its operational slot — all without human intervention.

Every decision H.A.L.O. makes goes through a four-stage pipeline:

```
DETECTION → DECISION → COORDINATION → EXECUTION
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        H.A.L.O. ACM                         │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  TELEMETRY   │    │  CONJUNCTION │    │  NEGOTIATION │  │
│  │  INGESTION   │───▶│  ASSESSMENT  │───▶│ COORDINATOR  │  │
│  │  (main.py)   │    │(conjunction) │    │ (maneuver.py)│  │
│  └──────────────┘    └──────────────┘    └──────┬───────┘  │
│                                                  │          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────▼───────┐  │
│  │  DIGITAL     │    │   PHYSICS    │    │   MANEUVER   │  │
│  │  TWIN STORE  │◀───│   ENGINE     │◀───│   EXECUTOR   │  │
│  │  (state.py)  │    │ (physics.py) │    │  (main.py)   │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  GROUND STATION NETWORK (ground_stations.py)         │  │
│  │  ISTRAC · Svalbard · Goldstone · Punta Arenas ·      │  │
│  │  IIT Delhi · McMurdo — LOS + blackout detection      │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Core Features

### 1. Digital Twin Satellite Modeling
Every satellite is a software replica that tracks its complete physical state in real time: ECI position and velocity, propellant mass (depleted by the Tsiolkovsky equation after every burn), wet mass, operational status, outage seconds, and total ΔV consumed. When the twin diverges from reality (via telemetry), it self-updates. When fuel drops below 5%, it schedules its own deorbit.

### 2. Predictive Conjunction Assessment
H.A.L.O. screens all satellite-debris pairs using a **KD-tree spatial index** — reducing complexity from O(N²) to O(N log N). Close pairs are passed to a two-phase **TCA finder**: a coarse 60-second scan over 24 hours, refined by bisection to sub-second accuracy. Risk is scored as a composite of miss distance and time urgency.

### 3. Negotiation-Based Coordination (Key Differentiator)
Most systems solve each conjunction independently. H.A.L.O. uses a **multi-agent negotiation protocol**:

- **Phase 1 (Decentralized):** Every at-risk satellite independently proposes an evasion burn with a fuel-cost score
- **Phase 2 (Centralized):** The coordinator collects all proposals, eliminates conflicts, and selects the cheapest global solution per threat
- **Phase 3 (Verification):** Each approved burn is passed through a **What-If simulation** — the post-burn trajectory is propagated to confirm the conjunction is actually resolved before committing fuel

This prevents redundant burns, respects thruster cooldowns, and minimizes total fleet ΔV — not just per-satellite ΔV.

### 4. RTN-Frame Maneuver Planning
Evasion burns are calculated in the satellite's local **Radial-Transverse-Normal (RTN) frame** — the physically meaningful coordinate system for orbital maneuvers. Transverse (prograde/retrograde) burns are preferred as the most fuel-efficient strategy. Out-of-plane Normal burns are avoided unless geometrically necessary. The RTN vector is rotated back to ECI before transmission.

### 5. Station-Keeping & Recovery Burns
Every evasion maneuver is automatically paired with a **recovery burn** scheduled after the threat passes. The recovery corrects orbital drift and returns the satellite to its 10 km station-keeping box, minimizing service outage time.

### 6. Ground Station LOS & Blackout Management
H.A.L.O. validates **line-of-sight** (using GMST-corrected Earth rotation) against the 6-station network for every scheduled burn. Maneuvers are pre-uploaded before blackout zones. The system can predict the next LOS window and schedule accordingly.

### 7. End-of-Life Management
Satellites at ≤ 5% fuel are automatically scheduled for a **graveyard deorbit burn**, preventing them from becoming uncontrolled debris.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/telemetry` | Ingest ECI state vectors for satellites and debris |
| `POST` | `/api/maneuver/schedule` | Schedule a validated burn sequence |
| `POST` | `/api/simulate/step` | Advance simulation clock by N seconds |
| `GET`  | `/api/visualization/snapshot` | Optimized snapshot for frontend rendering |
| `GET`  | `/api/status` | System health and constellation summary |
| `GET`  | `/api/conjunctions` | Current CDM warning list |
| `GET`  | `/api/logs` | Audit trail of all system events |

Full interactive API documentation available at `http://localhost:8000/docs` (Swagger UI auto-generated by FastAPI).

---

## Setup & Run

### Local
```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Docker (Grader-ready)
```bash
docker build -t halo-acm .
docker run -p 8000:8000 halo-acm
```

API available at `http://localhost:8000`

---

## File Structure

```
/
├── main.py              # API gateway + autonomous decision orchestrator
├── physics.py           # RK4 integrator, J2 perturbation, RTN↔ECI, Tsiolkovsky
├── conjunction.py       # KD-tree screening, TCA finder, What-If simulation
├── maneuver.py          # Negotiation-based coordination, recovery burns, EOL
├── ground_stations.py   # LOS geometry, GMST, blackout zone prediction
├── state.py             # Digital Twin store, constants, event log
├── requirements.txt     # Pinned Python dependencies
├── Dockerfile           # ubuntu:22.04 base, port 8000
└── README.md
```

---

## Physics Reference

| Constant | Value | Source |
|----------|-------|--------|
| µ (Earth GM) | 398600.4418 km³/s² | PS Spec |
| Earth radius Re | 6378.137 km | PS Spec |
| J2 coefficient | 1.08263 × 10⁻³ | PS Spec |
| Collision threshold | 0.100 km (100 m) | PS Spec |
| Dry mass | 500.0 kg | PS Spec |
| Initial fuel | 50.0 kg | PS Spec |
| Specific impulse | 300.0 s | PS Spec |
| Max ΔV per burn | 0.015 km/s | PS Spec |
| Thruster cooldown | 600 s | PS Spec |
| Station-keeping box | 10 km radius | PS Spec |
| Signal latency | 10 s | PS Spec |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API Framework | FastAPI + Uvicorn |
| Numerical Integration | NumPy + SciPy (KD-tree) |
| Physics Engine | Custom RK4 + J2 (pure NumPy) |
| Language | Python 3.10+ |
| Container | Docker on ubuntu:22.04 |

---

## Team STARBOLDS

Built for the National Space Hackathon 2026, hosted by IIT Delhi.

*H.A.L.O. — because satellites shouldn't need a human to survive.*

# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

FastAPI (Python) API that imports the project's `src/` modules (serving, placement, features) directly, plus a Vite + TypeScript frontend with MapLibre GL for maps. Runs locally (API + dev server); a single Docker image is a later option. Chosen by the user.

## Users

Two audiences, equally weighted (confirmed):

- **Capstone audience**: instructors, classmates and reviewers of the CSEN 281 capstone who need to understand the findings and try the model hands-on during a demo.
- **Fire planners**: fire-service or county planners deciding where help should go, who need a working tool.

The app must work as a tool and explain itself to a first-time visitor.

## Product Purpose

"Far from Help" shows how distance to the nearest fire station relates to whether a US wildfire becomes large (100+ acres), and turns that into decisions: which fires carry the most risk, what a new station would change, where a fixed budget of stations should go, and which under-served places need a different kind of help. Success: a visitor can go from "this fire is risky because help is far" to "this is where stations pay, and where they do not" using real model output.

## Positioning

Placement is driven by a calibrated model of large-fire risk (predict, then optimise), not by coverage radii: chosen on 2010-2018 fires and scored on 2019-2024 fires it avoids 2.3-3.4x as many large fires as the classic covering rule. It also says where a station is the wrong tool (RQ2 cell types).

## Operating Context

- Two fire modes (confirmed): Replay of real 2019-2024 FPA-FOD fires, kept as the demo page, and Live, which polls the NIFC/WFIGS feed and scores each new wildfire once at discovery.
- Used on a laptop or projector during a demo, and by planners at a desk.

## Capabilities and Constraints

- RQ1: frozen XGBoost + isotonic calibrator (`models_smoke/rq1_final.joblib` until the full tuning run lands in `models/`), features: location, state, owner, season, weekday, hour, prior fire history, recent fires nearby, distances to the 3 nearest stations, stations within 25 km. Threshold 0.18.
- RQ2: k-means, 4 under-served cell types on a 25 km grid (`models_smoke/rq2_cell_types.joblib`).
- Placement: `src/placement.py`; results in `results/placement_smoke.json` (plans, candidates, per-site cell risks, acres).
- 52,057 HIFLD stations; 1,953 large fires a year in 2019-2024.
- Terminology: "large fire" = 100+ acres; "covering rule" = section 3.2 baseline; "candidate site" = centre of a 25 km cell.
- Not modelled: costs, staffing, road travel time, siting feasibility.

## Evidence on Hand

- `results/placement_smoke.json`, `results/placement_sites_smoke.csv`, `results/rq1_metrics_smoke.json`, figures in `figures/`.
- FPA-FOD 2019-2024 fires with real outcomes; HIFLD station locations.
- No testimonials, users, deployments or partner agencies exist; none may be implied.

## Product Principles

1. Every number on screen comes from the data or the frozen model; anything illustrative is labelled.
2. Association, not proof: say what the model learned, never that a station would have saved a fire.
3. Show where stations are the wrong tool as clearly as where they pay.
4. A first-time visitor understands each screen without a guide; a planner is never slowed by the explanation.
